"""Adaptive stream regression tests, with CUDA and OpenCC checks when available."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from bridge_codec import load_archive, save_archive, compress
from dense.ordering import arrange, serialize
from dense.permutation import permute
from dense.phrases import expand, learn, predicted_words
from dense.tokens import prefix_decode, prefix_encode, undo_lanes
from dense.variants import fold, restore_ids, simple_encode, simple_decode, variant_stream
from normalize_text import normalize
from online_payload import command, parameters
from test_bridge import cli, BUILD
from tokenizer import frequency_tokens


class PrefixAndOrder(unittest.TestCase):
    def test_learned_tree_permutations(self):
        from dense.tree import POLICIES
        rng = np.random.default_rng(15)
        ids = rng.integers(0,284,13000,dtype="<u2")
        vocab = np.arange(284,dtype="<u4")
        for name in POLICIES:
            labels, new, _ = permute(vocab,ids,256,name)
            np.testing.assert_array_equal(labels[new],ids)
            np.testing.assert_array_equal(ids[ids>=128],new[ids>=128])

    def test_rare_escapes_and_limits(self):
        rng=np.random.default_rng(23)
        for size in (256,512,1024,2048,4096,8192):
            direct=128 if size==256 else size-64
            known=np.arange(direct+16384,dtype="<u2")
            rng.shuffle(known)
            code=prefix_encode(known,size)
            self.assertLess(int(code.max()),size)
            self.assertEqual(len(code),len(known)+16384)
            np.testing.assert_array_equal(prefix_decode(code,size),known)
            with self.assertRaises(ValueError):
                prefix_decode(np.asarray([direct],dtype="<u2"),size)
            with self.assertRaises(ValueError):
                prefix_decode(np.asarray([direct,direct],dtype="<u2"),size)
            with self.assertRaises(ValueError):
                prefix_encode(np.asarray([direct+16384],dtype="<u2"),size)

    def test_interleaving_with_short_tails(self):
        for n in (1,5,32,64,127,128,257,263,1003):
            for lanes in (1,8,64):
                values=np.arange(n,dtype="<u2")
                blocks=[]
                for i in range(0,n,128):
                    rows=np.array_split(values[i:i+128],lanes)
                    blocks.extend(x[j] for j in range(len(rows[0])) for x in rows if len(x)>j)
                np.testing.assert_array_equal(undo_lanes(np.array(blocks),128,lanes),values)

    def test_reordering(self):
        for n in (1,80,65535,65536,90000):
            lengths=np.array([0,n,0,3,7],dtype="<u4")
            order=np.asarray([4,2,3,1,0])
            blob=serialize(lengths,order)
            ids=np.arange(int(lengths.sum()))
            np.testing.assert_array_equal(arrange(arrange(ids,blob),blob,True),ids)
            with self.assertRaises(ValueError):
                arrange(ids,blob[:-1])
            with self.assertRaises(ValueError):
                arrange(ids[1:],blob)
            with self.assertRaises(ValueError):
                serialize(lengths,np.zeros(len(lengths),dtype=int))

    def test_dictionary(self):
        rng=np.random.default_rng(32)
        base=np.tile(rng.integers(0,150,153,dtype="<u2"),103)
        for kind in ("count","pmi"):
            original=base.copy()
            seq,rules=learn(base,150,512,512,kind,True)
            np.testing.assert_array_equal(original,base)
            self.assertLess(len(seq),len(base))
            np.testing.assert_array_equal(expand(seq,rules,len(base)),base)
            with self.assertRaises(ValueError):
                expand(seq,rules,len(base)-1)
            timeline,words=predicted_words(seq,seq,rules,len(base))
            view=[c for i in timeline if i>=0 for c in words[i]]
            np.testing.assert_array_equal(view,base)

    def test_online_parameters(self):
        self.assertEqual(parameters("tiny",4096),18510080)
        self.assertEqual(parameters("replay12",4096),101362048)
        self.assertEqual(parameters("replay6",4096),85518208)
        self.assertEqual(parameters("wide14",4096),231924224)
        with self.assertRaises(ValueError):
            command("tiny",259)

    @unittest.skipUnless((BUILD/"catalog.so").exists(),"make compact")
    def test_catalog_and_weights(self):
        from dense.compact import pack_vocab, unpack_vocab, pack_values, unpack_values, pack_index, unpack_index
        from dense.compact import pack_parameters, unpack_parameters
        rng=np.random.default_rng(50)
        for n in (1,2,17,255,1234,65535):
            values=rng.permutation(n).astype("<u2")
            np.testing.assert_array_equal(unpack_values(pack_values(values),n),values)
        for n in (17,777):
            points=rng.choice(0x110000,n,replace=False).astype("<u4")
            np.testing.assert_array_equal(unpack_vocab(pack_vocab(points),n),points)
            lengths=rng.integers(0,150000,n,dtype="<u4")
            index=serialize(lengths,rng.permutation(n))
            self.assertEqual(unpack_index(pack_index(index)),index)
        unit=bytes(range(256))*10
        self.assertEqual(unpack_parameters(pack_parameters(unit,2048)),unit)
        with self.assertRaises(ValueError):
            pack_values(np.zeros(10,dtype="<u2"))


class Adaptive(unittest.TestCase):
    def setUp(self):
        td=TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root=Path(td.name)
        self.src=self.root/"articles"
        self.src.mkdir()
        self.final=self.root/"normalized.txt"
        for i,word in enumerate(("中华人民共和国 國 後 后 后 髮","國際計算技術 国 北京 上海",
                                "研究對象與生活經驗", "AbCDE aBC 中文数据集，\n")):
            (self.src/str(i)).write_bytes((word*90).encode())
        (self.src/"empty").touch()
        normalize(self.src,self.final)
        self.want=self.final.read_bytes()
        self.archive=self.root/"data.brg"

    def test_staged_decode(self):
        pending = self.root/"pending.json"
        verified = self.root/"checked.json"
        cmd = [sys.executable, str(BUILD.parents[1]/"bridge_bench.py"), str(self.final), str(self.archive)]
        subprocess.run([*cmd, str(pending), "--normalized", "--mode", "zstd", "--encode-only"],
                       check=True, capture_output=True)
        staging=json.loads(pending.read_text())
        self.assertNotIn("verification", staging)
        self.assertFalse(pending.with_suffix(".html").exists())
        resume = [*cmd,str(verified),"--resume-encoding",str(pending),"--normalized"]
        subprocess.run(resume, check=True, capture_output=True)
        result=json.loads(verified.read_text())
        self.assertTrue(result["verification"]["verified"])
        self.assertEqual(result["encode"],staging["encode"])
        self.archive.write_bytes(self.archive.read_bytes()+b"!")
        err=subprocess.run(resume, capture_output=True)
        self.assertNotEqual(err.returncode,0)
        self.assertIn(b"changed after staging",err.stderr)

    @unittest.skipUnless((BUILD/"variants.so").exists() and importlib.util.find_spec("opencc"),
                         "optional OpenCC and make context")
    def test_variants(self):
        v,ids=frequency_tokens(self.want)
        for kind in ("han","case"):
            v2,base,variants,extras=fold(v,ids,kind)
            self.assertLess(len(extras),len(v))
            for mode in ("unicode","script","bands","cluster"):
                vocab,x,groups=permute(v2,base,512,mode,extras)
                for y in (restore_ids(x,variants,groups),
                          simple_decode(x,simple_encode(x,variants,groups),len(v)),
                          variant_stream(x,vocab,16,payload=variant_stream(
                              x,vocab,16,variants=variants.copy(),extras=groups))):
                    np.testing.assert_array_equal(vocab[y],v[ids])

    @unittest.skipUnless((BUILD/"variants.so").exists() and importlib.util.find_spec("opencc"),
                         "optional OpenCC and make context")
    def test_spelling_before_read(self):
        v,ids=frequency_tokens(self.want)
        v2,base,forms,groups=fold(v,ids,"han")
        metrics={}
        blob=variant_stream(base,v2,16,variants=forms.copy(),extras=groups,metrics=metrics)
        self.assertEqual(blob,variant_stream(base,v2,16,variants=forms.copy(),extras=groups))
        forecast={}
        restored=variant_stream(base,v2,16,payload=blob,metrics=forecast)
        predicted=forecast.pop("predictions")
        self.assertEqual(metrics,forecast)
        self.assertEqual(metrics["errors"],int(np.count_nonzero(restored!=predicted)))
        self.assertTrue(np.array_equal(v2[restored],v[ids]))
        # Changing the current spelling cannot influence its own forecast.
        i=np.flatnonzero(groups[base]>0)[100]
        forms[i]=int(forms[i]==0)
        changed=variant_stream(base,v2,16,variants=forms,extras=groups)
        other={}
        variant_stream(base,v2,16,payload=changed,metrics=other)
        np.testing.assert_array_equal(other["predictions"][:i+1],predicted[:i+1])

    @unittest.skipUnless((BUILD/"forms.so").exists() and importlib.util.find_spec("opencc"),
                         "optional OpenCC and make forms")
    def test_conditional_spelling(self):
        v,ids=frequency_tokens(self.want)
        v2,base,forms,groups=fold(v,ids,"han")
        for span in (-8,-3,0,5,16):
            metrics,side={},{}
            payload=variant_stream(base,v2,16,variants=forms.copy(),extras=groups,metrics=metrics,
                                   side=side,span=span,rate=10)
            self.assertEqual("style" in side,span>0)
            preview={}
            restored=variant_stream(base,v2,16,metrics=preview,payload=payload,side=side,span=span,rate=10)
            self.assertLess(preview["errors"],len(ids)//10)
            preview.pop("predictions")
            self.assertEqual(metrics,preview)
            self.assertTrue(np.array_equal(v2[restored],v[ids]))
            raw=variant_stream(base,v2,16,payload=payload,side=side,span=span,rate=10)
            np.testing.assert_array_equal(restored,raw)

    @unittest.skipUnless((BUILD/"forms.so").exists() and (BUILD/"catalog.so").exists()
                         and importlib.util.find_spec("opencc"),"optional make compact forms")
    def test_full_form_preview(self):
        report=self.root/"forms.json"
        cli(self.final,self.archive,report,"--mode","tokens","--payload-codec","context",
            "--normalized","--fold","han","--form-span",5,"--form-rate",10,"--form-preview",
            "--compact","--bit-budget","--mix-memory",16,"--variant-memory",16,"--direct-symbols",256,
            program="bridge_bench.py")
        x=json.loads(report.read_text())
        self.assertEqual(x["encode"]["spelling"],x["decode"]["spelling"])
        self.assertIn("style",x["encode"]["segments"])
        self.assertIn("字形预测",report.with_suffix(".samples.html").read_text())
        self.assertEqual(sum(x["encode"]["segments"].values()),self.archive.stat().st_size)

    @unittest.skipUnless((BUILD/"context_history").exists(),"make work/build/context_history")
    def test_match_history(self):
        # Several wraps of the history ring and a partial final prefix.
        final=self.root/"history.txt"
        final.write_bytes(self.want*6)
        result=json.loads(cli("encode",final,self.archive,"--mode","tokens","--normalized",
                              "--payload-codec","context","--mix-memory",15,"--direct-symbols",256,
                              "--features",447,"--mix-rate",5,"--bit-budget"))
        self.assertIn("tokens",result["segments"])
        self.assertAlmostEqual(result["bit_budget"]["model_bits"]/8, result["segments"]["tokens"], delta=6)
        self.assertEqual(result["bit_budget"]["characters"],len(final.read_text()))
        target=self.root/"decoded"
        cli("decode",self.archive,target)
        self.assertEqual(final.read_bytes(),(target/final.name).read_bytes())

    @unittest.skipUnless((BUILD/"context").exists(),"make context")
    def test_fresh_cpu_and_outer(self):
        data=json.loads(cli("encode",self.final,self.archive,"--mode","tokens","--normalized",
                            "--payload-codec","context","--mix-memory",16,"--direct-symbols",256))
        self.assertEqual(sum(data["segments"].values()),self.archive.stat().st_size)
        spec,parts=load_archive(self.archive)
        wrapper=self.root/"data.brg.zst"
        wrapper.write_bytes(compress(self.archive.read_bytes(),7))
        self.assertEqual((spec,parts),load_archive(wrapper))
        self.final.unlink()
        self.archive.unlink()
        for p in self.src.iterdir():
            p.unlink()
        self.src.rmdir()
        output=self.root/"decoded"
        cli("decode",wrapper,output,"--samples",6)
        self.assertEqual((output/self.final.name).read_bytes(),self.want)
        parts["tokens"]=parts["tokens"][:-1]
        save_archive(self.archive,spec,parts)
        self.assertIn("digest",cli("decode",self.archive,self.root/"bad",success=False))
        self.assertFalse((self.root/"bad").exists())

    @unittest.skipUnless((BUILD/"context_fusion").exists() and (BUILD/"catalog.so").exists(),
                         "make work/build/context_fusion compact")
    def test_learning_from_decoded_symbols(self):
        rng=np.random.default_rng(79)
        payload="".join(map(chr,rng.integers(0x4e00,0x6f00,size=18143))).encode()
        self.final.write_bytes(payload)
        cli("encode",self.final,self.archive,"--normalized","--mode","tokens","--payload-codec","context",
            "--direct-symbols",512,"--features",40379+65536*7,"--mix-memory",16,"--mix-rate",4,
            "--compact","--bit-budget")
        spec,parts=load_archive(self.archive)
        self.assertEqual(set(parts),{"tokens","vocab","manifest"})
        self.assertEqual(spec["adaptive"]["features"],40379+65536*7)
        self.final.unlink()
        dest=self.root/"fresh"
        cli("decode",self.archive,dest)
        self.assertEqual((dest/self.final.name).read_bytes(),payload)

    @unittest.skipUnless((BUILD/"context_cache").exists() and (BUILD/"catalog.so").exists(),
                         "make work/build/context_cache compact")
    def test_cache_roundtrip(self):
        # Include identifiers past cutoff and evict tokens in the recency ring.
        rng=np.random.default_rng(755)
        chars="".join(map(chr,rng.integers(0x4e00,0x5f00,22017)))
        want=(chars+"最近字符"*2048+chars[::-1]).encode()
        self.final.write_bytes(want)
        cli("encode",self.final,self.archive,"--normalized","--mode","tokens","--payload-codec","context",
            "--direct-symbols",512,"--order-policy","spectral","--features",7839163,"--mix-memory",16,
            "--mix-rate",3,"--compact")
        self.final.unlink()
        dest=self.root/"cache"
        cli("decode",self.archive,dest)
        self.assertEqual((dest/self.final.name).read_bytes(),want)

    @unittest.skipUnless((BUILD/"context_blend").exists() and (BUILD/"forms.so").exists(),
                         "make work/build/context_blend forms")
    def test_online_quotient(self):
        rng=np.random.default_rng(700)
        want="".join(map(chr, rng.integers(0x4e00,0x52a0,20000))).encode()
        self.final.write_bytes(want)
        stats=self.root/"online.json"
        cli(self.final,self.archive,stats,"--normalized","--mode","prior","--hint-bits",8,
            "--correction","adaptive","--quotient-memory",16,"--payload-codec","context",
            "--features",11574715,"--mix-memory",16,"--mix-rate",3,program="bridge_bench.py")
        result=json.loads(stats.read_text())
        self.assertTrue(result["verification"]["verified"])
        self.assertNotIn("weights",result["encode"]["segments"])
        self.assertGreater(result["encode"]["segments"]["edits"],0)
        self.assertGreater(result["encode"]["errors"],0)
        self.assertEqual(result["encode"]["prediction_sha256"],result["decode"]["prediction_sha256"])
        self.assertEqual(len(result["decode"]["samples"]),6)

    @unittest.skipUnless((BUILD/"context_radix").exists() and (BUILD/"catalog.so").exists(),
                         "make work/build/context_radix compact")
    def test_repack_and_radix(self):
        final=self.root/"data.txt"
        final.write_bytes(self.want*6)
        old=self.root/"old.json"
        cli(final,self.archive,old,"--normalized","--mode","tokens","--payload-codec","context",
            "--features",1979,"--mix-memory",15,"--mix-rate",5,"--bit-budget","--direct-symbols",256,
            program="bridge_bench.py")
        path=self.root/"new.json"
        target=self.root/"r.brg"
        cli(final,target,path,"--normalized","--repack",self.archive,old,program="bridge_bench.py")
        result=json.loads(path.read_text())
        self.assertTrue(result["verification"]["verified"])
        self.assertIn("compact",result["encode"]["spec"])
        self.assertEqual(result["encode"]["base_archive_bytes"],self.archive.stat().st_size)

    @unittest.skipUnless((BUILD/"context_plus").exists() and importlib.util.find_spec("opencc")
                         and importlib.util.find_spec("scipy"),"make extended and install encoder packages")
    def test_articles_and_aliases(self):
        args=["--mode","tokens","--payload-codec","context","--normalized","--fold","case",
              "--mix-memory",16,"--variant-memory",16,"--order-policy","cluster","--articles",
              self.src,"--features",27,"--direct-symbols",512,"--bit-budget"]
        for k,tail in enumerate((["--reverse"],["--phrases",256])):
            path=self.root/f"{k}.json"
            cli(self.final,self.archive,path,*args,*tail,program="bridge_bench.py")
            result=json.loads(path.read_text())
            self.assertTrue(result["verification"]["verified"])
            self.assertIn("variants",result["encode"]["segments"])
            groups=result["encode"]["bit_budget"]["groups"]
            self.assertEqual(sum(row["chars"] for row in groups.values()),len(self.want.decode()))
            self.assertIn("order",result["encode"]["segments"])
            if k==1:
                self.assertIn("phrases",result["encode"]["segments"])
            self.assertIn("原文与实际解码",path.with_suffix(".samples.html").read_text())

    @unittest.skipUnless((BUILD/"context_plus").exists() and importlib.util.find_spec("opencc")
                         and importlib.util.find_spec("scipy"),"make extended and install encoder packages")
    def test_retained_context_and_order(self):
        extra = "".join(map(chr,range(0x4e00,0x4e00+360)))
        (self.src/"more").write_bytes((extra*4).encode())
        normalized=self.root/"new.txt"
        normalize(self.src,normalized)
        args=["--mode","prior","--hint-bits",8,"--payload-codec","context","--normalized",
              "--mix-memory",16,"--variant-memory",16,"--articles",self.src,"--features",59,"--bit-budget"]
        for k,tail in enumerate(([],["--reverse","--order-policy","cluster","--fold","han"])):
            path=self.root/f"r{k}.json"
            cli(normalized,self.archive,path,*args,*tail,program="bridge_bench.py")
            result=json.loads(path.read_text())
            self.assertTrue(result["verification"]["verified"])
            self.assertIn("hints",result["encode"]["segments"])
            self.assertNotIn("stream_weights",result["encode"]["segments"])
            self.assertEqual("hint_map" in result["encode"]["segments"], bool(k))
            self.assertEqual(result["encode"]["prediction_sha256"],result["decode"]["prediction_sha256"])

    @unittest.skipUnless((BUILD/"causal.so").exists(),"make context")
    def test_causal_last_lane_cpu(self):
        from dense.causal import code_mixed
        from stream_model import StreamGRU
        torch.manual_seed(345)
        net=StreamGRU(8,13,16,16,1).half().eval()
        for n in (1,19,1024,4393):
            ids=np.random.default_rng(123).integers(0,256,n,dtype="<u2")
            args=net,torch.device("cpu"),n,16,dict(memory=16,rate=10)
            blob,_=code_mixed(*args,source=ids)
            out,_=code_mixed(*args,payload=blob)
            np.testing.assert_array_equal(ids,out)
            with self.assertRaises(ValueError):
                code_mixed(*args,payload=blob[:-1])


@unittest.skipUnless(torch.cuda.is_available() and (BUILD/"stream_rans.so").exists(),"CUDA rANS optional")
class GPU(unittest.TestCase):
    def test_causal_rans(self):
        from stream_model import StreamGRU
        from stream_rans import code_stream
        from model import configure
        dev=torch.device("cuda:0")
        configure(dev,4,True)
        rng=np.random.default_rng(321)
        for bits in (8,9,10,11):
            model=StreamGRU(bits,32,32,16,2).half().eval()
            for n in (1,3,17,65,129,3521,8193):
                ids=rng.integers(0,1<<bits,n,dtype="<u2")
                if n>1000:
                    ids[:n//2]=np.arange(n//2)%7
                for cache in (None,[50,160,300,520,840,1000,1200,1600]):
                    opts=dict(cache_odds=cache,align=128)
                    b,_=code_stream(model,dev,n,24,source=ids,**opts)
                    y,_=code_stream(model,dev,n,24,payload=b,**opts)
                    np.testing.assert_array_equal(ids,y)
                    with self.assertRaises(ValueError):
                        code_stream(model,dev,n,24,payload=b[:-1],**opts)
