"""Offline checks for the files shipped in a Git checkout."""
import csv
from hashlib import file_digest
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from publication.inputs import read_dataset, TARGET

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
WEIGHTS = ROOT / "weights/fixed"
CORPUS = DATA / "wiki30m.txt.zst"
MODEL = WEIGHTS / "code11-h96.safetensors"


class Publication(unittest.TestCase):
    @unittest.skipUnless(CORPUS.is_file(), "source-only distribution")
    def test_public_corpus_and_manifest(self):
        for line in (ROOT / "publication/SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            with (ROOT / name).open("rb") as stream:
                self.assertEqual(file_digest(stream, "sha256").hexdigest(), digest, name)
        text, cuts = read_dataset(DATA)
        self.assertEqual(len(cuts), 11693)
        self.assertEqual(text.count(b"\x1e"), 4406432)
        self.assertEqual(CORPUS.stat().st_size, 32071054)

    @unittest.skipUnless(MODEL.is_file(), "source-only distribution")
    def test_selected_checkpoint_matches_smallest_fixed_archive(self):
        with (ROOT / "statistics/all-archives.csv").open(encoding="utf-8-sig", newline="") as f:
            candidates = (r for r in csv.DictReader(f) if int(r["stored_weights_B"] or 0))
            best = min(candidates, key=lambda r: int(r["total_bytes"]))
        meta = json.loads(MODEL.with_suffix(".json").read_text())
        self.assertEqual(meta["source_sha256"], TARGET)
        deployment, = [row for row in meta["deployments"]
                       if row["archive"] == best["name"] + ".brg"]
        self.assertEqual(deployment["archive_sha256"], best["archive_sha256"])
        self.assertEqual(deployment["bytes"], int(best["stored_weights_B"]))
        self.assertEqual(deployment["plan"], json.loads((WEIGHTS / "mixed-plan.json").read_text())["bits"])

    @unittest.skipUnless(MODEL.is_file() and find_spec("torch") and find_spec("safetensors"),
                         "requires the fixed checkpoint, torch and safetensors")
    def test_single_checkpoint_restore(self):
        import torch
        from publication.weights import load_fixed, restore_pt
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            output = base / "imported"
            with self.assertRaisesRegex(ValueError, "No supported"):
                restore_pt(base, output)
            self.assertFalse(output.exists())
            restore_pt(WEIGHTS, output)
            model, cfg = load_fixed(MODEL)
            ck = torch.load(output / "bridge/code11-h96.pt", map_location="cpu", weights_only=True)
            self.assertEqual(ck["spec"], cfg["spec"])
            self.assertEqual(ck["source_sha256"], TARGET)
            for key, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, ck["state"][key]), key)
            with self.assertRaises(FileExistsError):
                restore_pt(WEIGHTS, output)
