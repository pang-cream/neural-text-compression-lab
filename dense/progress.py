"""Optional SwanLab telemetry for the live online Transformer encoder."""
from pathlib import Path
import re


def readings(log):
    # During replay NNCP prints lines beginning with R. They do not describe
    # new data, so omit these lines from the coding-rate time series.
    text = Path(log).read_text(errors="replace")
    scores = [(int(a), int(b)) for a, b in re.findall(r"online_progress=(\d+) hits=(\d+)", text)]
    for line in text.splitlines():
        fields = line.split()
        if (len(fields) != 6 or not all(x.isdigit() for x in fields[:3])
                or int(fields[1]) == 0):
            continue
        step, seen, size = map(int, fields[:3])
        metrics = {"code/累计位每符号": size * 8 / seen,
                   "code/编码进度_百万符号": seen / 1e6,
                   "code/最近一段位每符号": float(fields[3]), "code/符号每秒": float(fields[4])*1e3}
        i = min(seen//65536, len(scores))
        if i:
            prefix, correct = scores[i-1]
            metrics["code/在线预测累计准确率"] = correct / prefix
        yield step, metrics


class Progress:
    def __init__(self, enabled, name, log, meta, directory):
        self.run = None
        self.last = -1
        self.log = log
        if enabled:
            try:
                import swanlab
                config = {k: meta.get(k) for k in ("source_bytes", "tokens", "profile", "symbols", "sorted",
                                                   "online_tokens", "fold", "order_policy","reverse","phrases",
                                                   "phrase_score","options")}
                config.update(gpu=meta["signature"]["gpu"], stored_transformer_bytes=0)
                self.run = swanlab.init(project="Interesting", workspace="pang_cream",
                                        experiment_name=name, log_dir="work/logs/swanlab",
                                        mode="cloud", config=config)
                (directory / "run-id.txt").write_text(self.run.id+"\n")
            except Exception as error:
                print(f"SwanLab setup error: {error}", flush=True)

    def __call__(self):
        if self.run is None:
            return
        try:
            for step, metrics in readings(self.log):
                if step > self.last:
                    self.run.log(metrics, step=step)
                    self.last = step
        except Exception as error:
            print(f"SwanLab progress error: {error}", flush=True)

    def finish(self):
        if self.run:
            self()
            self.run.finish()
