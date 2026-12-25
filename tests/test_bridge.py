"""CPU regression tests. Build the native helpers with 'make all context' first."""
import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import json

import numpy as np
import torch
from torch import nn

from bridge_codec import apply_edits, corrections, load_archive, save_archive, compress, unpack
from bridge_inference import load_model, pack_model
from bridge_rans import QuotientStream
from bridge_text import restore_utf8
from character_samples import edits_for_sample
from codec import restore
from context_model import make_model
from context_table import context_groups, first_occurrences, fit_labels, predict_labels, fit_interleaved
from corpus import compare, tokenize
from normalize_text import collapse, normalize
from tokenizer import decode_codepoints, frequency_tokens
from train import save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT/"work"/"build"
torch.set_num_threads(2)


def cli(*args, success=True, program="bridge_codec.py"):
    result = subprocess.run([sys.executable, str(ROOT/program), *map(str,args)],
                            capture_output=True, text=True)
    if (result.returncode==0)!=success:
        raise AssertionError(f"{args}: {result.stderr} {result.stdout}")
    return result.stdout if success else result.stderr


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.clean = TemporaryDirectory()
        self.addCleanup(self.clean.cleanup)
        self.root = Path(self.clean.name)
        self.src = self.root / "source"
        (self.src / "empty-dir").mkdir(parents=True)
        (self.src / "中").mkdir()
        (self.src/"00").write_bytes("甲  \n，".encode())
        (self.src/"01").write_bytes("。  乙".encode()+b"\xe7")
        (self.src/"02").write_bytes(b"\x94\xb2\xff")
        (self.src/"03").touch()
        (self.src/"中"/"a").write_bytes("乙  \n  ，\t甲𠮷ā".encode())
        self.want = "甲\x1e乙甲".encode()+b"\xff"+"乙\x1e甲𠮷ā".encode()

    def test_merge_and_boundaries(self):
        meta,raw = tokenize(self.src)
        offsets = [x["offset"] for x in meta["files"]]+[len(raw)]
        data, sizes = collapse(raw, offsets)
        self.assertEqual(data,self.want)
        self.assertEqual(sizes,[0,4,10,11,11,len(self.want)])
        tree = self.root/"tree"
        stats = normalize(self.src,tree,self.root/"tok",True)
        self.assertEqual(stats["placeholders"],2)
        self.assertEqual(stats["tokens"],10)
        self.assertEqual((tree/"01").read_bytes(),"乙甲".encode())
        self.assertEqual((tree/"02").read_bytes(),b"\xff")
        self.assertTrue((tree/"empty-dir").is_dir())
        self.assertEqual((tree/"03").stat().st_size,0)
        self.assertEqual(tokenize(tree)[1],data)
        self.assertEqual(normalize(self.src,tree,self.root/"tok",True),stats)
        (tree/"00").write_bytes(b"different")
        with self.assertRaises(ValueError):
            normalize(self.src,tree,tree=True)

    def test_identity_and_non_utf8(self):
        rng=np.random.default_rng(41)
        data=bytes(range(256))*11 + self.want + rng.bytes(2049)
        alphabet, ids=frequency_tokens(data)
        self.assertEqual(decode_codepoints(alphabet,ids),data)
        if (BUILD/"bridge_text.so").exists():
            a,b=restore_utf8(alphabet,ids,-1,b"",b"",len(data),3)
            self.assertEqual(a.tobytes(),data)
            self.assertEqual(b.tobytes(),data)
            with self.assertRaises(ValueError):
                restore_utf8(alphabet,ids,-1,b"",b"",len(data)-1,2)

    def test_tree_rejects_corruption(self):
        manifest,raw=tokenize(self.src)
        dest=self.root/"out"
        for field,value in [("offset",1),("length",-1),("sha256","0"*64),("path","../bad"),("path","/bad")]:
            meta=deepcopy(manifest)
            meta["files"][0][field]=value
            with self.assertRaises(ValueError):
                restore(meta,memoryview(raw),dest)
            self.assertFalse(dest.exists())
        restore(manifest,memoryview(raw),dest)
        self.assertTrue(compare(self.src,dest)["verified"])
        with self.assertRaises(FileExistsError):
            restore(manifest,memoryview(raw),dest)

    def test_fresh_bench(self):
        final=self.root/"final"
        normalize(self.src,final,tree=True)
        for mode,opts in (("zstd",[]),("tokens",["--payload-codec","lzma4"]),
                          ("prior",["--hint-bits","2"]),("table",["--neighbors","2"])):
            archive=self.root/(mode+".brg")
            report=self.root/(mode+".json")
            cli(final,archive,report,"--normalized","--mode",mode,"--repeats",2,*opts,program="bridge_bench.py")
            x=json.loads(report.read_text())
            self.assertEqual(x["verification"]["sha256"],sha256(self.want).hexdigest())
            self.assertTrue(x["verification"]["verified"])
            self.assertEqual(len(x["trials"]),2)
            self.assertEqual(sum(x["encode"]["segments"].values()),archive.stat().st_size)
            if mode in ("prior","table"):
                self.assertIn("最终恢复文本",report.with_suffix(".samples.html").read_text())

    def test_invalid_and_truncated(self):
        dest=self.root/"out"
        archive=self.root/"archive"
        cli("encode",self.src,archive,"--mode","tokens","--normalized",success=False)
        self.assertFalse(archive.exists())
        cli("encode",self.src,archive,"--mode","zstd")
        good=archive.read_bytes()
        for data in (b"",b"wrong",good[:12],good[:-1],good+b"x",bytes([0])+good[1:]):
            archive.write_bytes(data)
            with self.assertRaises(ValueError):
                load_archive(archive)
        archive.write_bytes(good)
        spec,parts=load_archive(archive)
        raw=unpack(parts["raw"])
        parts["raw"]=compress(b"X"+raw[1:],3)
        save_archive(archive,spec,parts)
        self.assertIn("SHA-256",cli("decode",archive,dest,success=False))
        self.assertFalse(dest.exists())

    @unittest.skipUnless((BUILD/"bridge_rans.so").is_file(),"make all")
    def test_neural_no_edits_guard_and_fresh_decode(self):
        source=self.root/"normalized.txt"
        source.write_bytes(("甲乙丙丁戊己庚辛壬癸\x1e"*19+"甲乙").encode())
        vocab,ids=frequency_tokens(source.read_bytes())
        spec=dict(symbols=len(vocab),block=16,stride=2,hidden=16,width=8,layers=1,
                  architecture="residue",cell="lstm",single_code=True,hint_bits=2)
        torch.manual_seed(43)
        model=make_model(spec)
        with torch.no_grad():
            for w in model.parameters():
                w.zero_()
        ck=self.root/"weights.pt"
        archive=self.root/"test.brg"
        save_checkpoint(ck,model,spec,sha256(source.read_bytes()).hexdigest(),{})
        cmd=["encode",source,archive,"--mode","bridge","--normalized","--checkpoint",ck,
             "--device","cpu","--threads",2,"--batch",4,"--precision","int6","--weight-layout","symbols"]
        self.assertIn("prediction errors",cli(*cmd,"--correction","none",success=False))
        self.assertFalse(archive.exists())
        x=json.loads(cli(*cmd,"--correction","rans"))
        ck.unlink()
        raw=source.read_bytes()
        source.unlink()
        y=json.loads(cli("decode",archive,self.root/"fresh","--threads",2,"--samples",6))
        self.assertEqual((self.root/"fresh"/source.name).read_bytes(),raw)
        self.assertEqual(x["prediction_sha256"],y["prediction_sha256"])
        self.assertEqual(x["targets"],len(ids))
        self.assertGreater(x["errors"],0)
        self.assertTrue(any(r["restored"]!=r["predicted"] for r in y["samples"]))


class CodingTests(unittest.TestCase):
    def test_edit_alignment(self):
        for a,b,lost,extra in [("文本可恢复","文本恢复",1,0),("文本恢复","文本可恢复",0,1)]:
            stats=edits_for_sample(a,b)
            self.assertEqual(stats["aligned_missing"],lost)
            self.assertEqual(stats["aligned_inserted"],extra)
            self.assertEqual(stats["aligned_substituted"],0)

    def test_bitmap(self):
        rng=np.random.default_rng(1)
        for bits in (0,2,5,8,11):
            for n in (1,7,8,9,43,12001):
                x=rng.integers(0,14255,n,dtype="<u2")
                p=x & ((1<<bits)-1)
                stream=corrections(x,p,bits,14255)
                np.testing.assert_array_equal(apply_edits(p,stream,bits,14255),x)
                with self.assertRaises(ValueError):
                    apply_edits(p,stream[:-1],bits,14255)

    def test_packed_symbol_equivalence(self):
        torch.manual_seed(24)
        for width in range(1,19):
            model=nn.Sequential(nn.Embedding(41,width,padding_idx=40),nn.Linear(width,width+1),
                                nn.LayerNorm(width+1)).half()
            for bits in (4,5,6,7,8):
                fmt=f"int{bits}"
                symbols=pack_model(model,fmt,layout="symbols")
                a=deepcopy(model)
                load_model(a,symbols,fmt,layout="symbols")
                with self.assertRaises(ValueError):
                    load_model(a,symbols[:-1],fmt,layout="symbols")
                if bits!=7:
                    b=deepcopy(model)
                    load_model(b,pack_model(model,fmt),fmt)
                    for x,y in zip(a.parameters(),b.parameters(),strict=True):
                        self.assertTrue(torch.equal(x,y))
                else:
                    for origin,q in zip(model.parameters(),a.parameters(),strict=True):
                        err=(origin.float()-q.float()).abs().max()
                        self.assertLessEqual(err,origin.abs().max()/126+.002)

    @unittest.skipUnless((BUILD/"context_index.so").is_file(),"make all")
    def test_context_index(self):
        rng=np.random.default_rng(543)
        for n in (1,2,17,64,225,2049):
            for extra in (0,1):
                for symbols in (1,4,14255):
                    a=rng.integers(0,symbols,n+extra,dtype=np.uint16)
                    y=rng.integers(0,symbols,n,dtype=np.uint16)
                    for k in (1,2,4,8):
                        order,groups,starts=context_groups(a,n,k)
                        labels,stats=fit_labels(y,order,groups,starts)
                        ref=predict_labels(labels,order,groups)
                        leaders=first_occurrences(a,n,k,4)
                        table,predicted,actual=fit_interleaved(y,leaders,symbols)
                        self.assertEqual(stats,actual)
                        np.testing.assert_array_equal(ref,predicted)
                        np.testing.assert_array_equal(table[order[starts]],labels)

    @unittest.skipUnless((BUILD/"bridge_rans.so").is_file(),"make all")
    def test_quotient_roundtrip(self):
        rng=np.random.default_rng(651)
        for n in (1,7,2047,2048,2049,11113):
            src=rng.integers(0,14255,n,dtype="<u2")
            hints=src&2047
            scores=torch.randn(64,(n+63)//64,7)
            enc=QuotientStream(n,11,2,actual=src)
            enc.push(scores)
            stream=enc.finish(hints)
            dec=QuotientStream(n,11,2,payload=stream)
            dec.push(scores)
            np.testing.assert_array_equal(src,dec.finish(hints))
            with self.assertRaises(ValueError):
                short=QuotientStream(n,11,2,payload=stream[:-1])
                short.push(scores)
                short.finish(hints)

    @unittest.skipUnless((BUILD/"bridge_rans.so").exists(), "make all")
    def test_long_rans_block(self):
        rng=np.random.default_rng(801)
        n=2*262144+119
        src=rng.integers(0,14255,n,dtype="<u2")
        hints=src&2047
        scores=torch.randn(64,(n+63)//64,7)
        h=torch.from_numpy(np.pad(hints.astype("int32"),(0,(-n)%64))).view(-1,64).T
        args={"wide":True,"symbols":14255,"temperature":.8}
        enc=QuotientStream(n,11,3,actual=src,**args)
        enc.push(scores,h)
        blob=enc.finish(hints)
        dec=QuotientStream(n,11,3,payload=blob,**args)
        dec.push(scores,h)
        np.testing.assert_array_equal(src,dec.finish(hints))
        with self.assertRaises(ValueError):
            dec=QuotientStream(n,11,3,payload=blob[:-1],**args)
            dec.push(scores,h)
