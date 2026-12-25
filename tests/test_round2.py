"""Regression tests for the independent online decoders. No GPU or torch needed."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from io import BytesIO
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from bridge_report import record
from corpus import compare
from dense.adaptive import implementation, symbol_classes
from dense.duet import attach, configure, schedule, split
from dense.variants import restore_ids, variant_stream
from release import collect

ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/"work"/"build"
TYPED=414686651


class Frame(unittest.TestCase):
    def test_final_coefficient_export_roundtrip_and_sizes(self):
        import struct
        from dense.snapshot import convert
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            rows=folder/"final-weights.tsv"
            rows.write_text("scale\tF32\nembed\tBF16\t3\t4\n")
            raw=bytes(range(28))
            (folder/"final-weights.bin").write_bytes(raw)
            out=folder/"sample.safetensors"
            info=convert(folder,out,13,{"profile":"tiny"})
            self.assertEqual(info["by_dtype"],{"F32":1,"BF16":12})
            data=out.read_bytes()
            n,=struct.unpack_from("<Q",data)
            meta=json.loads(data[8:n+8])
            self.assertEqual(n%8,0)
            self.assertEqual(meta["embed"]["shape"],[3,4])
            self.assertEqual(meta["embed"]["data_offsets"],[4,28])
            self.assertEqual(data[8+n:],raw)
            self.assertEqual(sha256(data).hexdigest(),info["sha256"])
            if importlib.util.find_spec("safetensors"):
                from safetensors import safe_open
                with safe_open(out,framework="pt") as model:
                    self.assertEqual(model.get_tensor("embed").shape,(3,4))
            with self.assertRaises(FileExistsError):
                convert(folder,out,13,{})
            with self.assertRaises(ValueError):
                convert(folder,folder/"bad",14,{})
            rows.write_text("embed\tF32\nembed\tBF16\t3\t4\n")
            with self.assertRaises(ValueError):
                convert(folder,folder/"bad",13,{})
            self.assertFalse((folder/"bad").exists())

    @unittest.skipUnless((BUILD/"route.so").is_file() and importlib.util.find_spec("scipy"),
                         "requires SciPy and make route")
    def test_trigram_restore_including_empty_articles(self):
        from dense.route import cluster
        from dense.ordering import arrange, serialize
        rng=np.random.default_rng(4672)
        for count in (1,2,5,29,67):
            lengths=rng.integers(0,48,count,dtype="<u4")
            lengths[0]=0
            ids=rng.integers(0,8,int(lengths.sum()),dtype="<u2")
            route=cluster(ids,lengths)
            index=serialize(lengths,route)
            np.testing.assert_array_equal(arrange(arrange(ids,index),index,True),ids)
            np.testing.assert_array_equal(route,cluster(ids,lengths))

    def test_cpu_rates_and_greedy_hits(self):
        from dense.cpu_training import from_logs, from_path
        from dense.stack import branch_quality, program
        c="tokens=10 bytes=2 extra path_hits=3\ntokens=22 bytes=7 extra path_hits=5\n"
        d=c.replace("bytes=2","bytes=6").replace("bytes=7","bytes=11")
        merged=from_logs(c,d,22,11)
        self.assertEqual(merged["hits"],5)
        self.assertAlmostEqual(merged["rows"][-1]["acc"],2/12)
        self.assertAlmostEqual(merged["loss"],4*np.log(2))
        with self.assertRaises(ValueError):
            from_logs(c,d.replace("hits=3","hits=2"),22,11)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"first.path"
            raw=np.zeros((20,14),dtype="<u2")
            raw[:,1:10]=1<<14
            raw[1::2,0]=3  # ties go left
            raw.tofile(path)
            info=dict(count=len(raw),depth=9,stack={"mlp":128},
                      symbol_sha256=sha256(raw[:,0].tobytes()).hexdigest())
            self.assertEqual(program(info).name,"stack_mlp")
            report=from_path(path,info,len(raw)*9)
            self.assertEqual(report["hits"],10)
            self.assertAlmostEqual(report["loss"],9*np.log(2))
            with self.assertRaises(ValueError):
                from_path(path,info,7.)
            log=Path(tmp)/"summary.log"
            log.write_text("branch=1 symbols=20 greedy_hits=9 nll=130.0\n"
                           "branch=0 symbols=20 greedy_hits=10 nll=100.0\n")
            data={}
            branch_quality([log],info,data,True)
            self.assertEqual(data["branch_quality"][0]["hits"],10)
            self.assertAlmostEqual(data["branch_curve"][0]["loss"],5)
            info["stack"].update(extra_policies=["history"])
            with self.assertRaises(ValueError):
                program(info)
            with self.assertRaises(ValueError):
                branch_quality([log],info,data)
            info["stack"]["mlp"]=256
            self.assertEqual(program(info).name,"ensemble_mlp")

    def test_tail_sizes_for_every_tree_order(self):
        from dense.tree import learn
        rng=np.random.default_rng(152)
        for n in (4,5,7,8,9,33,63,105):
            ids=rng.integers(0,n+8,1701,dtype="<u2")
            for method in ("pairing","topic","history"):
                p=learn(ids,n,method)
                np.testing.assert_array_equal(np.sort(p),np.arange(n))
                np.testing.assert_array_equal(learn(ids,n,method),p)

    def test_block_loss_keeps_replayed_symbols_separate(self):
        from dense.training_report import measurements, replay_metrics
        data=np.zeros((2*102400+13,14),dtype="<u2")
        data[:,2:]=1<<14
        data[::2,1]=1
        report=measurements(data,102400,102400)
        self.assertEqual(report["hits"],len(data)//2)
        self.assertEqual(report["replay_symbols"],2*102400)
        self.assertAlmostEqual(report["loss"],12*np.log(2),places=8)
        replay_metrics(report["rows"],"R 25 102400 - 3.000 27.01 0.01\rR 50 204800 - 2.100 27.03 0.01\n")
        self.assertAlmostEqual(report["rows"][0]["replay_sample_loss"],np.log(2)*3)
        self.assertNotIn("replay_sample_loss",report["rows"][-1])
        data[4,7]=0
        with self.assertRaises(ValueError):
            measurements(data,102400,102400)

    def test_package_must_match_tested_manifest(self):
        from dense.size_report import bind_decoder
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"example.tar.xz"
            raw=b"runtime"
            manifest=f"{sha256(raw).hexdigest()}  decoder.cpp\n".encode()
            def pack(content):
                with tarfile.open(path,mode="w:xz") as tar:
                    for name,data in (("decoder.cpp",content),("SHA256SUMS",manifest)):
                        entry=tarfile.TarInfo("decoder/"+name)
                        entry.size=len(data)
                        tar.addfile(entry,BytesIO(data))
            example=dict(name="demo",decoder_manifest_sha256=sha256(manifest).hexdigest(),
                         decoder_package=None,total_bytes=273,further_zstd=None,source_bytes=5000)
            pack(raw)
            a=example.copy()
            bind_decoder(a,path)
            self.assertEqual(a["deployment_bytes"],273+path.stat().st_size)
            with self.assertRaises(ValueError):
                bind_decoder(a,path)
            pack(raw+b"*")
            with self.assertRaises(ValueError):
                bind_decoder(example,path)

    def test_header_length_count_and_mixture(self):
        header=b"arbitrary metadata"+(133).to_bytes(4,"big")
        packed=attach(header,b"main")
        self.assertEqual(split(packed,133),(b"main",header))
        with self.assertRaises(ValueError):
            split(packed,132)
        for n in (0,1,2,6,2+len(header)):
            with self.assertRaises(ValueError):
                split(packed[:n],133)
        with self.assertRaises(ValueError):
            attach(bytes(65536),b"data")
        cfg=dict(features=TYPED,mix=True,profile="wide14",signature=dict(gpu="first"))
        def devices(i=0):
            return (("first","A"),("second","B"))[i]
        with patch("dense.duet.cuda_device",side_effect=devices):
            for profile,amount in (("tiny",50),("replay6",0),("replay6",100)):
                with self.assertRaises(ValueError):
                    configure(cfg,profile,amount)
            cfg["peer"]=configure(cfg,"replay6",75)
            self.assertEqual(schedule(cfg),("A","B"))
            self.assertEqual(implementation(cfg),"_duet")
        with patch("dense.duet.cuda_device",return_value=("first","A")):
            with self.assertRaises(ValueError):
                schedule(cfg)

    def test_types_and_long_tail(self):
        short=np.array([ord(c) for c in "國乙1Aa年月日十第の\x1e"],dtype="<u4")
        codes=symbol_classes(short,len(short)-1,256)
        self.assertEqual(codes[:len(short)],bytes([4,4,1,2,3,5,6,7,8,9,11,0]))
        self.assertEqual(codes[len(short):],bytes([15])*(256-len(short)))
        vocab=np.arange(1024,dtype="<u4")+0x4e00
        types=symbol_classes(vocab,-1,512)
        self.assertEqual(types[448:],bytes([15])*64)

    def test_lanes_starting_inside_escapes(self):
        from dense.stack import boundaries, peel
        from dense.tokens import prefix_encode
        rng=np.random.default_rng(34)
        for n in (1,29,90,2088,49151,99763):
            raw=prefix_encode(rng.integers(0,1200,n,dtype="<u2"),512)
            flags=boundaries(raw,512,12288)
            i=0
            for j in range(0,len(raw),12288):
                lanes=np.array_split(raw[j:j+12288],64)
                for k,lane in enumerate(lanes):
                    tail=bool(i and len(lane) and raw[i-1]>=448)
                    self.assertEqual(flags[64*(j//12288)+k],tail)
                    i+=len(lane)
        header=b"model"+(103).to_bytes(4,"big")
        payload=(len(header).to_bytes(2,"little")+header)*3+b"123456789"
        self.assertEqual(peel(payload,103),([header]*3,b"123456789"))
        for data in (b"",payload[:-10],payload[1:]):
            with self.assertRaises(ValueError):
                peel(data,103)

    def test_three_previews_and_independent_counts(self):
        from dense.stack import sampled_predictions
        from dense.tokens import prefix_encode, prefix_decode
        rng=np.random.default_rng(153)
        ids=prefix_encode(rng.integers(0,900,8192,dtype="<u2"),512)
        permutation=np.arange(512,dtype="<u2")
        rng.shuffle(permutation[:448])
        other=permutation[ids]
        other[np.flatnonzero(ids>=448)+1]=ids[np.flatnonzero(ids>=448)+1]
        def distribute(s):
            parts=[]
            for start in range(0,len(s),4096):
                lanes=np.array_split(s[start:start+4096],64)
                parts.extend(l[j] for j in range(len(lanes[0])) for l in lanes if j<len(l))
            return np.asarray(parts,dtype="<u2")
        wrong=ids.copy()
        wrong[1::4]=(wrong[1::4]+1)%448
        top=np.stack([distribute(s) for s in (ids,wrong,other)],axis=1).ravel()
        metrics=dict(online_hits=len(ids),peer_hits=np.count_nonzero(wrong==ids),tree_hits=len(ids))
        guesses=sampled_predictions(top,ids,other,permutation,4096,metrics)
        np.testing.assert_array_equal(guesses,ids)
        np.testing.assert_array_equal(metrics["_other_guesses"][0],wrong)
        def display(g):
            return prefix_decode(ids,512,g)[1]
        np.testing.assert_array_equal(display(metrics["_other_guesses"][1]),display(ids))
        metrics["tree_hits"]-=1
        with self.assertRaises(ValueError):
            sampled_predictions(top,ids,other,permutation,4096,metrics)

    @unittest.skipUnless((BUILD/"forms.so").is_file(),"make forms")
    def test_links_pairs_and_odd_tail(self):
        random=np.random.default_rng(712)
        for n in (1,2,11,10267):
            base=random.integers(0,14,n,dtype="<u2")
            extras=np.array([1,1,1,0,1,2,1,1,1,3,0,1,1,1],dtype="u1")
            vocab=np.arange(len(extras)+int(extras.sum()),dtype="<u4")+0x4e00
            forms=random.integers(0,extras[base]+1,dtype="u1")
            original=restore_ids(base,forms,extras)
            basic=None
            for version in (4,5):
                opts=dict(span=0,rate=4,split=1,form_version=version)
                info,parts,checks={},{},{}
                archive=variant_stream(base,vocab,15,variants=forms.copy(),extras=extras,side=parts,
                                       metrics=info,**opts)
                restored=variant_stream(base,vocab,15,side=parts,metrics=checks,payload=archive,**opts)
                np.testing.assert_array_equal(restored,original)
                decoded=variant_stream(base,vocab,15,side=parts,payload=archive,**opts)
                np.testing.assert_array_equal(decoded,original)
                pred=checks.pop("predictions")
                self.assertEqual(np.count_nonzero(pred!=original),info["errors"])
                if version==4:
                    basic=pred
                else:
                    np.testing.assert_array_equal(checks.pop("baseline_predictions"),basic)
                    self.assertEqual(info["pair_bytes"]+info["mask_bytes"],len(parts["style"]))
                    if n>1000:
                        self.assertGreater(info["pair_count"],300)
                    for bad in (parts["style"][:-1],parts["style"]+b"!"):
                        with self.assertRaises(ValueError):
                            variant_stream(base,vocab,15,side={"style":bad},payload=archive,**opts)
                self.assertEqual(info,checks)

    @unittest.skipUnless((BUILD/"stack").exists(),"make stack-cpu")
    def test_bits_back_trees_and_damage(self):
        # Degenerate constants, an incomplete final group and a long tail.
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            rng=np.random.default_rng(765)
            for n,lstm in ((2,1),(2073,1),(6091,0)):
                from dense.tokens import prefix_encode
                x=prefix_encode(rng.integers(0,770,n,dtype="<u2"),512)
                perm=np.arange(512,dtype="<u2")
                rng.shuffle(perm[:448])
                y=perm[x]
                tail=np.flatnonzero(x>=448)+1
                y[tail]=x[tail]
                perm.tofile(d/"mapping")
                types=rng.integers(0,15,512,dtype="u1")
                types.tofile(d/"first.types")
                inv=np.argsort(perm)
                types[inv].tofile(d/"second.types")
                env=dict(os.environ,BRG_COUNT=str(len(x)),BRG_DEPTH="9",BRG_LSTM=str(lstm),
                         BRG_FEATURES=str(TYPED),BRG_MEMORY="15",BRG_RATE="1",BRG_BLOCK="0")
                def execute(*args,ok=True):
                    proc=subprocess.run([str(BUILD/"stack"),*args],cwd=d,capture_output=True,env=env)
                    self.assertEqual(proc.returncode==0,ok,proc.stderr)
                    return proc.stdout
                x.tofile(d/"first")
                y.tofile(d/"second")
                execute("measure","0","first")
                execute("measure","1","second")
                stats=json.loads(execute("pack"))
                self.assertEqual(stats["prior_bytes"],1)
                self.assertLessEqual(stats["mixture_bits"],max(stats["first_bits"],stats["second_bits"])+1)
                for name in ("first","second","first.path","second.path"):
                    (d/name).unlink()
                execute("decode")
                self.assertEqual((d/"decoded.ids").read_bytes(),x.tobytes())
                payload=(d/"payload").read_bytes()
                (d/"payload").write_bytes(payload+b"!")
                execute("decode",ok=False)
                (d/"payload").write_bytes(payload[:8])
                execute("decode",ok=False)

    def test_multi_tree_catalog_framing(self):
        from dense.ensemble import bundle, unpack
        maps=[b"ab",b"cd",b"efgh"]
        data=bundle(maps)
        self.assertEqual(unpack(data,3),maps)
        for bad in (data[:-1],data+b"!",b"\xff\xff"+data[2:],b"",b"\x00\x00"+data[2:]):
            with self.assertRaises(ValueError):
                unpack(bad,3)
        for count in (1,2,4,8):
            with self.assertRaises(ValueError):
                unpack(data,count)

    @unittest.skipUnless((BUILD/"ensemble").exists(),"make ensemble")
    def test_multiple_selectors_and_escaped_segments(self):
        # Set BRG_FULL_TEST=1 to put an escaped ID exactly across a prior
        # boundary. The decoder runs with no input IDs or training paths.
        n=262145 if os.environ.get("BRG_FULL_TEST")=="1" else 1793
        rng=np.random.default_rng(1763)
        ids=rng.integers(0,448,n,dtype="<u2")
        ids[2:4]=[450,71]
        ids[-2:]=[449,187]
        cls=rng.integers(0,15,512,dtype="u1")
        k=3
        env=dict(os.environ,BRG_COUNT=str(n),BRG_DEPTH="9",BRG_LSTM="1",
                 BRG_FEATURES=str(TYPED),BRG_MEMORY="15",BRG_RATE="1",BRG_BLOCK="0",
                 BRG_WORKERS="2",BRG_TREES=str(k),BRG_COSTS="1")
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            def run(*args,cwd=root,ok=True):
                p=subprocess.run([str(BUILD/"ensemble"),*args],cwd=cwd,capture_output=True,env=env)
                self.assertEqual(p.returncode==0,ok,p.stderr)
                return p.stdout
            for i in range(k):
                d=root/str(i)
                d.mkdir()
                perm=np.arange(512,dtype="<u2")
                if i:
                    rng.shuffle(perm[:448])
                perm.tofile(d/"mapping")
                cls[np.argsort(perm)].tofile(d/"first.types")
                stream=perm[ids]
                stream[[3,-1]]=ids[[3,-1]]
                stream.tofile(d/"input.ids")
                run("measure","0","input.ids",cwd=d)
                (d/"input.ids").unlink()
            st=json.loads(run("pack-many"))
            self.assertEqual(st["prior_bytes"],k*((n+262143)//262144))
            self.assertEqual(len(st["individual_bits"]),k)
            costs=np.fromfile(root/"costs",dtype="<f4")
            self.assertEqual(len(costs),n)
            self.assertAlmostEqual(st["mixture_bits"],costs.sum(dtype=np.float64),delta=.1)
            (root/"costs").unlink()
            for i in range(k):
                (root/str(i)/"first.path").unlink()
            run("decode-many")
            self.assertEqual((root/"decoded.ids").read_bytes(),ids.tobytes())
            payload=root/"payload"
            clean=payload.read_bytes()
            for bad in (clean[:7],clean+b"!",b""):
                payload.write_bytes(bad)
                run("decode-many",ok=False)
            payload.write_bytes(clean)
            (root/"1"/"mapping").write_bytes(bytes(1024))
            run("decode-many",ok=False)

    @unittest.skipUnless((BUILD/"forms.so").is_file(),"make forms")
    def test_mask_carries_all_first_pass_information(self):
        random=np.random.default_rng(108)
        for length in (1,3,83,9734):
            base=random.integers(0,32,length,dtype="<u2")
            extras=np.arange(32,dtype="u1")%4
            labels=np.arange(32+int(extras.sum()),dtype="<u4")+0x4e00
            forms=random.integers(0,extras[base]+1,dtype="u1")
            original=restore_ids(base,forms,extras)
            for threshold in (19,50,85,100):
                parts={}
                info={}
                common=dict(span=0,form_version=3,rate=4)
                blob=variant_stream(base,labels,15,variants=forms.copy(),extras=extras,side=parts,
                                    split=threshold,metrics=info,**common)
                self.assertEqual(len(parts["style"]),1+(np.count_nonzero(extras)+7)//8)
                decoded={}
                raw=variant_stream(base,labels,15,side=parts,payload=blob,metrics=decoded,**common)
                np.testing.assert_array_equal(raw,original)
                guess=decoded.pop("predictions")
                self.assertEqual(decoded,info)
                self.assertEqual(np.count_nonzero(guess!=raw),info["errors"])
                with self.assertRaises(ValueError):
                    variant_stream(base,labels,15,payload=blob,side={"style":parts["style"][:-1]},**common)

    def test_one_and_many_lanes_after_cache_reset(self):
        rng=np.random.default_rng(33)
        raw=rng.integers(0,512,41053,dtype="<u2")
        raw[22000:28000]=raw[199:6199]
        with TemporaryDirectory() as root:
            d=Path(root)
            (d/"data").write_bytes(raw.tobytes())
            (d/"types").write_bytes(bytes(range(16))*32)
            for flags,model in ((146251707,"classic"),(TYPED,"classic"),(951557563,"classic"),
                                (TYPED,"score"),(TYPED,"lstm")):
                helper=BUILD/("context"+implementation({"features":flags,"mixer":model}))
                if not helper.exists():
                    self.skipTest(f"make work/build/{helper.name}")
                env=dict(os.environ,BRG_FEATURES=str(flags),BRG_DIRECT_CLASSES=str(d/"types"))
                for lanes in (1,64):
                    def run(mode,label,dest,success=True):
                        cmd=[str(helper),mode,str(d/label),str(d/dest),str(len(raw)),"9",str(lanes),"15","1"]
                        r=subprocess.run(cmd,capture_output=True,env=env)
                        self.assertEqual(r.returncode==0,success,r.stderr)
                    run("c","data","pack")
                    run("d","pack","recovered")
                    self.assertEqual((d/"data").read_bytes(),(d/"recovered").read_bytes())
                    (d/"short").write_bytes((d/"pack").read_bytes()[:-6])
                    run("d","short","partial",False)

    @unittest.skipUnless(importlib.util.find_spec("opencc") and (BUILD/"context_fields").is_file(),
                         "requires OpenCC and make work/build/context_fields")
    def test_isolated_directory_restore(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            package=d/"deployment"
            for filename,data in collect("cpu","20261221").items():
                dest=package/filename
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(data)
            subprocess.run(["make","-j3","forms","compact","work/build/bridge_text.so",
                            "work/build/context_fields"],cwd=package,check=True,capture_output=True)
            source=d/"source"
            (source/"parts/empty").mkdir(parents=True)
            (source/"000").touch()
            (source/"parts/数据").write_text(("中國\x1e中国2026年甲乙國月日"*43)+
                                         "".join(map(chr,range(0x4e00,0x5050))),encoding="utf-8")
            (source/"parts/2").write_bytes(b"Aa1\x1eZ"*93)
            archive=d/"test.brg"
            report=d/"test.json"
            cmd=[sys.executable,str(ROOT/"bridge_bench.py"),str(source),str(archive),str(report),
                 "--normalized","--mode","tokens","--payload-codec","context","--fold","han",
                 "--form-span","0","--form-split","85","--form-rate","4","--form-preview",
                 "--direct-symbols","512","--features",str(TYPED),"--mix-memory","16",
                 "--variant-memory","16","--mix-rate","1","--fast-utf8","--compact",
                 "--bit-budget","--decoder",str(package)]
            subprocess.run(cmd,check=True,capture_output=True)
            a=json.loads(report.read_text())
            row=record("test",a)
            self.assertEqual(len(a["decode"]["samples"]),6)
            self.assertEqual(row["total_bytes"],archive.stat().st_size)
            self.assertGreater(row["style_B"],0)
            self.assertEqual(row["files"],3)
            self.assertEqual(row["decoder_manifest_sha256"],sha256((package/"SHA256SUMS").read_bytes()).hexdigest())
            output=d/"out"
            deploy=[sys.executable,"-Es","bridge_codec.py","decode",str(archive),str(output)]
            subprocess.run(deploy,cwd=package,check=True,capture_output=True)
            self.assertEqual(compare(source,output)["sha256"],row["sha256"])
            data=bytearray(archive.read_bytes())
            data[len(data)//2]^=2
            archive.write_bytes(data)
            damaged=d/"bad"
            err=subprocess.run([*deploy[:-1],str(damaged)],cwd=package,capture_output=True)
            self.assertNotEqual(err.returncode,0)
            self.assertFalse(damaged.exists())


if __name__=="__main__":
    unittest.main()
