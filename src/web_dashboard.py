"""
Noise-Robust SER — Interactive Web Dashboard (Group 14)
Features:
  Tab 1 — 🎯 Live Demo     : test unseen speakers (Actors 21-24) or custom WAVs, switch SNR & noise type, compare Clean vs 20/10/0 dB
  Tab 2 — 📊 Results       : multi-SNR robustness table, per-class metrics, 4 high-res charts, INT8 edge benchmark, PDF export
  Tab 3 — 🏋️ Train Model   : live epoch + batch progress bars, real-time loss/accuracy charts
Uses Python standard library (ThreadingHTTPServer) — zero external web framework dependencies and Python 3.14 compatible.
"""

import base64
import io
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import soundfile as sf

from src import config
from src.demo_predict import (
    compare_all_noise_conditions,
    deterministic_clip_seed,
    load_inference_model,
    predict_emotion_from_audio,
)
from src.feature_extraction import load_and_preprocess_audio
from src.noise_augmentation import NOISE_TYPE_NAMES

PROGRESS_FILE = config.OUTPUT_DIR / "training_progress.json"
HISTORY_FILE = config.OUTPUT_DIR / "training_history.json"
REPORT_FILE = config.OUTPUT_DIR / "test_classification_report.txt"
SUMMARY_FILE = config.OUTPUT_DIR / "evaluation_summary.json"
CONFUSION_IMG = config.OUTPUT_DIR / "confusion_matrix.png"
CURVES_IMG = config.OUTPUT_DIR / "training_validation_curves.png"
SNR_IMG = config.OUTPUT_DIR / "snr_robustness_comparison.png"
F1_IMG = config.OUTPUT_DIR / "per_class_f1_chart.png"

_training_proc: subprocess.Popen | None = None
_training_lock = threading.Lock()
_model_lock = threading.Lock()
_MODEL_MTIME = 0.0
_CACHED_MODEL = None


def get_latest_model():
    global _MODEL_MTIME, _CACHED_MODEL
    ckpt_path = config.CHECKPOINT_DIR / "best_hybrid_ser_model.pth"
    with _model_lock:
        if ckpt_path.exists():
            mtime = ckpt_path.stat().st_mtime
            if _CACHED_MODEL is None or mtime > _MODEL_MTIME:
                print(f"Loading/Updating model weights from {ckpt_path.name}...")
                _CACHED_MODEL = load_inference_model(ckpt_path)
                _MODEL_MTIME = mtime
        elif _CACHED_MODEL is None:
            _CACHED_MODEL = load_inference_model()
        return _CACHED_MODEL


def _img_b64(path: Path) -> str:
    if not path.exists():
        return ""
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


def _default_idle_progress() -> dict:
    history = {}
    if HISTORY_FILE.exists():
        try:
            history = json.loads(HISTORY_FILE.read_text())
        except Exception:
            history = {}
    if history.get("val_acc"):
        n_ep = len(history["val_acc"])
        best_val = max(history["val_acc"])
        return {
            "status": "done",
            "epoch": n_ep,
            "total_epochs": n_ep,
            "batch": 120,
            "total_batches": 120,
            "epoch_pct": 100.0,
            "overall_pct": 100.0,
            "train_loss": round(history["train_loss"][-1], 4),
            "train_acc": round(history["train_acc"][-1], 2),
            "val_loss": round(history["val_loss"][-1], 4),
            "val_acc": round(history["val_acc"][-1], 2),
            "best_val_acc": round(best_val, 2),
            "elapsed_min": round(sum(history.get("epoch_times", [])) / 60.0, 1),
            "eta_min": 0.0,
            "stopped_early": False,
            "stop_reason": f"Loaded completed run ({n_ep} epochs, Best Val Acc: {best_val:.2f}%).",
            "history": history,
        }
    return {
        "status": "idle",
        "epoch": 0,
        "total_epochs": 0,
        "batch": 0,
        "total_batches": 0,
        "epoch_pct": 0.0,
        "overall_pct": 0.0,
        "train_loss": 0.0,
        "train_acc": 0.0,
        "val_loss": 0.0,
        "val_acc": 0.0,
        "best_val_acc": 0.0,
        "elapsed_min": 0.0,
        "eta_min": 0.0,
        "stopped_early": False,
        "stop_reason": "",
        "history": {},
    }


def _ensure_clean_progress_on_startup():
    """Avoid wiping completed training history on dashboard restart."""
    if not PROGRESS_FILE.exists():
        _write_progress_payload(_default_idle_progress())
        return
    try:
        data = json.loads(PROGRESS_FILE.read_text())
        if data.get("status") == "training":
            # Stale interrupted state from an earlier session
            _write_progress_payload(_default_idle_progress())
    except Exception:
        _write_progress_payload(_default_idle_progress())


def _write_progress_payload(payload: dict):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(payload, f)


def _read_progress() -> dict:
    try:
        data = json.loads(PROGRESS_FILE.read_text())
        if data.get("status") == "training":
            with _training_lock:
                proc_alive = _training_proc is not None and _training_proc.poll() is None
            # Also permit external terminal train.py runs if ts is fresh (< 90s)
            ts_age = time.time() - float(data.get("ts", 0))
            if not proc_alive and ts_age > 90:
                return _default_idle_progress()
        return data
    except Exception:
        return _default_idle_progress()


def _read_results_summary() -> dict:
    if SUMMARY_FILE.exists():
        try:
            rep = json.loads(SUMMARY_FILE.read_text())
            rep["curves_b64"] = _img_b64(CURVES_IMG)
            rep["confusion_b64"] = _img_b64(CONFUSION_IMG)
            rep["snr_chart_b64"] = _img_b64(SNR_IMG)
            rep["f1_chart_b64"] = _img_b64(F1_IMG)
            return rep
        except Exception:
            pass

    # Fallback if evaluation_summary.json isn't generated yet
    result = {
        "protocol": "Strict Speaker-Disjoint LOSO",
        "total_test_samples": 240,
        "accuracy": 0.0,
        "macro_f1": 0.0,
        "weighted_f1": 0.0,
        "snr_breakdown": [],
        "noise_type_breakdown": [],
        "per_class": [],
        "edge_benchmark": {"parameters": 931976, "fp32_size_mb": 3.57, "fp32_latency_ms": 17.0},
        "curves_b64": _img_b64(CURVES_IMG),
        "confusion_b64": _img_b64(CONFUSION_IMG),
        "snr_chart_b64": _img_b64(SNR_IMG),
        "f1_chart_b64": _img_b64(F1_IMG),
    }
    if REPORT_FILE.exists():
        for line in REPORT_FILE.read_text().splitlines():
            if line.startswith("Test Accuracy:"):
                result["accuracy"] = float(line.split(":")[1].strip().replace("%", ""))
            elif line.startswith("Macro F1-Score:"):
                result["macro_f1"] = float(line.split(":")[1].strip().replace("%", ""))
            elif line.startswith("Weighted F1:"):
                result["weighted_f1"] = float(line.split(":")[1].strip().replace("%", ""))
            else:
                parts = line.split()
                if len(parts) == 5 and parts[0] not in ("accuracy", "macro", "weighted"):
                    try:
                        result["per_class"].append({
                            "emotion": parts[0],
                            "precision": round(float(parts[1]) * 100, 2),
                            "recall": round(float(parts[2]) * 100, 2),
                            "f1": round(float(parts[3]) * 100, 2),
                            "support": int(parts[4]),
                        })
                    except ValueError:
                        pass
    return result


def parse_multipart_upload(body: bytes, content_type: str) -> tuple[str, bytes] | tuple[None, None]:
    """Python 3.14 safe multipart/form-data file extractor (no deprecated cgi module)."""
    m = re.search(r"boundary=([^\s;]+)", content_type)
    if not m:
        return None, None
    boundary = m.group(1).strip('"').encode("latin-1")
    delimiter = b"--" + boundary
    for part in body.split(delimiter):
        if b"filename=" not in part:
            continue
        sep_idx = part.find(b"\r\n\r\n")
        if sep_idx == -1:
            continue
        headers = part[:sep_idx].decode("utf-8", errors="ignore")
        fn_match = re.search(r'filename="([^"]+)"', headers)
        filename = fn_match.group(1) if fn_match else "upload.wav"
        payload = part[sep_idx + 4:]
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        return filename, payload
    return None, None


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Noise-Robust SER Dashboard — Group 14</title>
<style>
:root{
  --pri:#1e40af;--pri2:#1d4ed8;--bg:#f1f5f9;--card:#fff;
  --txt:#0f172a;--muted:#64748b;--bdr:#e2e8f0;
  --green:#16a34a;--red:#dc2626;--orange:#ea580c;--purple:#7c3aed;
}
*{box-sizing:border-box;margin:0;padding:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;}
body{background:var(--bg);color:var(--txt);min-height:100vh;}

.topbar{background:linear-gradient(135deg,#0f172a,#1e3a8a,#1e40af);color:#fff;
        padding:16px 28px;display:flex;align-items:center;justify-content:space-between;
        box-shadow:0 2px 10px rgba(0,0,0,.22);}
.topbar h1{font-size:1.15rem;font-weight:800;letter-spacing:.2px;}
.topbar p{font-size:.78rem;opacity:.85;margin-top:3px;}
.badge-grp{background:rgba(255,255,255,.16);padding:5px 14px;border-radius:20px;font-size:.78rem;font-weight:700;white-space:nowrap;}

.tab-nav{display:flex;gap:6px;padding:14px 28px 0;background:#e2e8f0;border-bottom:2px solid #cbd5e1;}
.tab-btn{padding:10px 22px;border:none;border-radius:8px 8px 0 0;background:transparent;
         font-size:.88rem;font-weight:700;color:var(--muted);cursor:pointer;
         border-bottom:3px solid transparent;transition:all .18s;}
.tab-btn.active{background:#fff;color:var(--pri);border-bottom:3px solid var(--pri);}
.tab-btn:hover:not(.active){background:rgba(255,255,255,.65);}

.tab-panel{display:none;padding:22px 28px;max-width:1340px;margin:0 auto;}
.tab-panel.active{display:block;}

.card{background:var(--card);border-radius:12px;padding:20px;
      border:1px solid var(--bdr);box-shadow:0 2px 8px rgba(0,0,0,.04);margin-bottom:18px;}
.card h2{font-size:1rem;font-weight:700;color:#1e3a8a;
         border-bottom:2px solid #eff6ff;padding-bottom:8px;margin-bottom:14px;}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:20px;}
@media(max-width:820px){.grid2{grid-template-columns:1fr;}}

label{display:block;font-size:.82rem;font-weight:600;color:#334155;margin-bottom:5px;}
select,input[type=file],input[type=number]{width:100%;padding:9px 12px;border-radius:8px;
  border:1px solid #cbd5e1;font-size:.86rem;background:#fff;margin-bottom:14px;}
.radio-row{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px;}
.radio-pill input{display:none;}
.radio-pill label{padding:7px 14px;background:#f1f5f9;border-radius:20px;margin:0;
  cursor:pointer;font-size:.8rem;border:1.5px solid transparent;transition:all .15s;}
.radio-pill input:checked+label{background:#dbeafe;border-color:var(--pri);
  color:var(--pri);font-weight:700;}

.btn{display:inline-flex;align-items:center;justify-content:center;gap:7px;padding:10px 18px;
     border-radius:8px;border:none;font-weight:700;font-size:.86rem;cursor:pointer;transition:all .18s;}
.btn-blue{background:var(--pri);color:#fff;}  .btn-blue:hover{background:var(--pri2);}
.btn-purple{background:#6d28d9;color:#fff;}  .btn-purple:hover{background:#5b21b6;}
.btn-green{background:#15803d;color:#fff;}   .btn-green:hover{background:#166534;}
.btn-red{background:#b91c1c;color:#fff;}     .btn-red:hover{background:#991b1b;}
.btn-gray{background:#e2e8f0;color:#1e293b;} .btn-gray:hover{background:#cbd5e1;}
.btn:disabled{opacity:.5;cursor:not-allowed;}
.btn-row{display:flex;gap:10px;flex-wrap:wrap;}
.btn-row .btn{flex:1;min-width:170px;}

.result-box{display:none;margin-top:8px;}
.emo-badge{display:inline-block;padding:6px 16px;border-radius:24px;
  font-size:1.05rem;font-weight:800;text-transform:uppercase;margin-bottom:8px;}
.emo-angry{background:#fee2e2;color:#b91c1c;}  .emo-happy{background:#fef9c3;color:#92400e;}
.emo-sad{background:#e0e7ff;color:#3730a3;}    .emo-calm{background:#d1fae5;color:#065f46;}
.emo-neutral{background:#f1f5f9;color:#475569;} .emo-fear{background:#ffe4e6;color:#9f1239;}
.emo-disgust{background:#fef3c7;color:#78350f;} .emo-surprise{background:#dcfce7;color:#15803d;}
.conf-label{font-size:.84rem;color:var(--muted);margin-bottom:12px;}
.prob-row{display:flex;align-items:center;gap:8px;margin-bottom:6px;font-size:.82rem;}
.prob-label{width:70px;text-align:right;font-weight:600;text-transform:capitalize;}
.prob-bar-wrap{flex:1;background:#f1f5f9;border-radius:4px;height:10px;overflow:hidden;}
.prob-bar{height:100%;background:linear-gradient(90deg,#3b82f6,#6366f1);border-radius:4px;transition:width .4s ease;}
.prob-val{width:46px;font-size:.78rem;color:var(--muted);}
.latency-row{display:flex;gap:10px;margin-top:12px;flex-wrap:wrap;}
.lat-chip{background:#f8fafc;border:1px solid var(--bdr);border-radius:8px;
          padding:8px 12px;font-size:.76rem;flex:1;min-width:120px;}
.lat-chip span{display:block;font-size:.98rem;font-weight:800;color:var(--pri);}
audio{width:100%;margin-top:8px;border-radius:8px;}

.compare-banner{background:#f0fdf4;border:1px solid #bbf7d0;color:#166534;border-radius:8px;
                padding:10px 14px;font-size:.84rem;font-weight:600;margin-bottom:12px;}
.compare-banner.warn{background:#fefce8;border-color:#fde047;color:#854d0e;}

.metric-chips{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:14px;}
.chip{background:#eff6ff;border:1px solid #bfdbfe;border-radius:10px;
      padding:12px 14px;flex:1;min-width:130px;text-align:center;}
.chip .val{font-size:1.35rem;font-weight:800;color:var(--pri);}
.chip .lbl{font-size:.74rem;color:var(--muted);margin-top:2px;}

.tbl{width:100%;border-collapse:collapse;font-size:.82rem;}
.tbl th{background:#eff6ff;padding:8px 12px;text-align:left;font-weight:700;color:#1e3a8a;}
.tbl td{padding:7px 12px;border-bottom:1px solid #f1f5f9;}
.tbl tr:last-child td{border:none;}
.f1-bar{display:inline-block;height:8px;border-radius:4px;
        background:linear-gradient(90deg,#3b82f6,#6366f1);vertical-align:middle;}
.pill-ok{background:#dcfce7;color:#166534;padding:2px 8px;border-radius:12px;font-size:.74rem;font-weight:700;}
.pill-diff{background:#fee2e2;color:#991b1b;padding:2px 8px;border-radius:12px;font-size:.74rem;font-weight:700;}

.prog-wrap{margin:10px 0;}
.prog-label{display:flex;justify-content:space-between;font-size:.8rem;
            font-weight:600;color:var(--muted);margin-bottom:4px;}
.prog-bg{background:#e2e8f0;border-radius:8px;height:18px;overflow:hidden;}
.prog-fill{height:100%;border-radius:8px;transition:width .4s ease;
           background:linear-gradient(90deg,#3b82f6,#6366f1);}
.prog-fill.green{background:linear-gradient(90deg,#22c55e,#16a34a);}
.status-dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;}
.dot-idle{background:#94a3b8;} .dot-train{background:#f59e0b;animation:pulse 1s infinite;}
.dot-done{background:#22c55e;}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.stat-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:14px 0;}
.stat-box{background:#f8fafc;border:1px solid var(--bdr);border-radius:8px;
          padding:10px;text-align:center;}
.stat-box .v{font-size:1.05rem;font-weight:800;color:var(--pri);}
.stat-box .l{font-size:.72rem;color:var(--muted);margin-top:2px;}

.result-img{width:100%;border-radius:8px;border:1px solid var(--bdr);}
.img-placeholder{background:#f8fafc;border:2px dashed #cbd5e1;border-radius:8px;
  padding:36px;text-align:center;color:var(--muted);font-size:.86rem;}

.export-bar{display:flex;gap:10px;align-items:center;justify-content:space-between;flex-wrap:wrap;margin-bottom:14px;}
.print-only{display:none;}

@media print{
  @page{size:A4 portrait;margin:12mm;}
  body{background:#fff!important;-webkit-print-color-adjust:exact;print-color-adjust:exact;}
  .topbar{background:#1e3a8a!important;-webkit-print-color-adjust:exact;print-color-adjust:exact;}
  .tab-nav,.no-print,#tab-demo,#tab-train{display:none!important;}
  #tab-results{display:block!important;padding:12px 0!important;}
  .print-only{display:block!important;margin-bottom:10px;font-size:.8rem;color:#475569;}
  .card{box-shadow:none;border:1px solid #cbd5e1;break-inside:avoid;margin-bottom:12px;padding:14px;}
  .grid2{grid-template-columns:1fr 1fr!important;gap:12px!important;}
}
</style>
</head>
<body>

<div class="topbar">
  <div>
    <h1>🎙️ Noise-Robust Speech Emotion Recognition</h1>
    <p>Hybrid 2D CNN-BiLSTM Architecture · RAVDESS Corpus · Strict LOSO & Multi-SNR Benchmark</p>
  </div>
  <div class="badge-grp">👥 Group 14 · BE Project 2026</div>
</div>

<div class="tab-nav no-print">
  <button class="tab-btn active" onclick="showTab('demo',this)">🎯 Live Demo</button>
  <button class="tab-btn" onclick="showTab('results',this)">📊 Results & Export PDF</button>
  <button class="tab-btn" onclick="showTab('train',this)">🏋️ Train Model</button>
</div>

<!-- ══════════ TAB 1: LIVE DEMO ══════════ -->
<div id="tab-demo" class="tab-panel active">
  <div class="grid2">
    <div class="card">
      <h2>🎵 Audio & Acoustic Environment Setup</h2>
      <label>Select Sample Recording (Prioritizes Unseen Test Speakers Actors 21–24)</label>
      <select id="sampleSel" onchange="onSampleChange()"><option>Loading samples…</option></select>

      <label>Or Upload Custom WAV Recording</label>
      <input type="file" id="customFile" accept=".wav,.flac" onchange="onFileUpload(this)">
      <div id="uploadStatus" style="font-size:.78rem;color:#15803d;margin:-8px 0 12px;display:none;"></div>

      <label>🌫️ Signal-to-Noise Ratio (SNR Level)</label>
      <div class="radio-row" id="noiseGroup">
        <div class="radio-pill"><input type="radio" name="noise" id="n-clean" value="clean" checked><label for="n-clean">🔇 Clean</label></div>
        <div class="radio-pill"><input type="radio" name="noise" id="n-20" value="20"><label for="n-20">🟢 20 dB</label></div>
        <div class="radio-pill"><input type="radio" name="noise" id="n-10" value="10"><label for="n-10">🟡 10 dB</label></div>
        <div class="radio-pill"><input type="radio" name="noise" id="n-0" value="0"><label for="n-0">🔴 0 dB</label></div>
      </div>

      <label>🌆 Background Noise Type</label>
      <select id="noiseTypeSel">
        <option value="auto">🎲 Deterministic Mixed Soundscape (Auto)</option>
        <option value="babble">🗣️ Multi-Talker Babble / Cafe</option>
        <option value="traffic">🚗 Street Vehicular Traffic</option>
        <option value="pink">🌊 Pink Ambient Noise (1/f)</option>
        <option value="white">📻 White Gaussian Static</option>
      </select>

      <div class="btn-row">
        <button class="btn btn-blue" id="analyzeBtn" onclick="analyze()">⚡ Analyze Single Condition</button>
        <button class="btn btn-purple" id="compareBtn" onclick="compareAll()">⚖️ Compare Clean vs 20/10/0 dB</button>
      </div>

      <div id="audioWrap" style="margin-top:14px;display:none;">
        <label style="margin-top:0">🔊 Processed Audio Playback (<span id="audioLbl">Clean</span>)</label>
        <audio id="audioPlayer" controls></audio>
      </div>
    </div>

    <div class="card">
      <h2>🧠 Prediction & Latency Output</h2>
      <div id="resultPlaceholder" style="color:var(--muted);font-size:.88rem;padding:40px 10px;text-align:center;">
        Select an unseen speaker clip (Actors 21–24) and click <b>Analyze</b> or <b>Compare Clean vs 20/10/0 dB</b>.
      </div>
      <div class="result-box" id="resultBox">
        <div id="trueLblNote" style="font-size:.78rem;color:var(--muted);margin-bottom:6px;"></div>
        <div id="emoBadge" class="emo-badge"></div>
        <div class="conf-label">Model Confidence: <b id="confVal"></b> · Environment: <b id="envVal"></b></div>
        <div id="probBars"></div>
        <div class="latency-row">
          <div class="lat-chip">⚙️ Log-Mel + CMVN<span id="latFeat"></span></div>
          <div class="lat-chip">🧠 CNN-BiLSTM Pass<span id="latModel"></span></div>
          <div class="lat-chip">⏱️ End-to-End<span id="latTotal"></span></div>
        </div>
      </div>
      <div id="loadingSpinner" style="display:none;text-align:center;padding:36px;color:var(--pri);font-weight:600;">
        ⏳ Running acoustic preprocessing & Hybrid CNN-BiLSTM inference…
      </div>
    </div>
  </div>

  <!-- 4-Condition Robustness Comparison Panel -->
  <div class="card" id="compareCard" style="display:none;">
    <h2>⚖️ Cross-SNR Noise Robustness Verification (Same Clip Under Clean, 20 dB, 10 dB, 0 dB)</h2>
    <div id="compareSummary" class="compare-banner"></div>
    <table class="tbl">
      <thead>
        <tr>
          <th>Condition</th>
          <th>Soundscape</th>
          <th>Predicted Emotion</th>
          <th>Confidence</th>
          <th>Matches Clean?</th>
          <th>Neural Latency</th>
          <th>Audio</th>
        </tr>
      </thead>
      <tbody id="compareBody"></tbody>
    </table>
  </div>
</div>

<!-- ══════════ TAB 2: RESULTS & PDF EXPORT ══════════ -->
<div id="tab-results" class="tab-panel">
  <div class="export-bar no-print">
    <div style="font-size:.84rem;color:var(--muted);">
      Showing official Speaker-Disjoint LOSO test metrics from <code>outputs/evaluation_summary.json</code>
    </div>
    <div style="display:flex;gap:10px;">
      <button class="btn btn-blue" onclick="loadResults()">🔄 Refresh Results</button>
      <button class="btn btn-green" onclick="window.print()">🖨️ Export Complete Report as PDF</button>
    </div>
  </div>

  <div class="print-only">
    <b>Formal Evaluation Report</b> · Generated from Noise-Robust SER Platform · Protocol: Strict Leave-One-Speaker-Out (LOSO) · Evaluated: <span id="evalTimePrint"></span>
  </div>

  <div class="card">
    <h2>📈 Overall Benchmark Summary — Strictly Unseen Speakers (Actors 21–24)</h2>
    <div class="metric-chips" id="metricChips">Loading…</div>
    <p style="font-size:.78rem;color:var(--muted);" id="protocolNote">
      Loading protocol summary…
    </p>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>🌫️ Performance Across Noise Levels (SNR Breakdown)</h2>
      <table class="tbl">
        <thead>
          <tr><th>Acoustic Condition</th><th>Samples</th><th>Accuracy</th><th>Macro F1</th><th>Consistency vs Clean</th></tr>
        </thead>
        <tbody id="snrBody"><tr><td colspan="5">Loading…</td></tr></tbody>
      </table>
      <div id="soundscapeNote" style="margin-top:12px;font-size:.78rem;color:var(--muted);"></div>
    </div>

    <div class="card">
      <h2>⚡ Edge Deployment & INT8 Quantization Benchmark</h2>
      <table class="tbl">
        <thead><tr><th>Model Variant</th><th>Model Size</th><th>CPU Inference Latency</th><th>Test Accuracy</th></tr></thead>
        <tbody id="edgeBody"><tr><td colspan="4">Loading…</td></tr></tbody>
      </table>
      <p style="margin-top:10px;font-size:.76rem;color:var(--muted);">
        Target edge constraint: &lt;50 ms forward pass on CPU. Both FP32 and Dynamic INT8 satisfy real-time constraints.
      </p>
    </div>
  </div>

  <div class="card">
    <h2>📋 Per-Emotion Classification Report (8 Classes)</h2>
    <table class="tbl">
      <thead><tr><th>Emotion</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>F1 Bar</th><th>Support</th></tr></thead>
      <tbody id="classBody"><tr><td colspan="6">Loading…</td></tr></tbody>
    </table>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>📊 Multi-Condition Noise Robustness Chart</h2>
      <div id="snrImgWrap"><div class="img-placeholder">Run evaluate.py to generate SNR robustness chart.</div></div>
    </div>
    <div class="card">
      <h2>🎯 Per-Class Precision, Recall & F1 Chart</h2>
      <div id="f1ImgWrap"><div class="img-placeholder">Run evaluate.py to generate per-class F1 chart.</div></div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>📉 Training & Validation Curves</h2>
      <div id="curvesWrap"><div class="img-placeholder">Training curves will appear here.</div></div>
    </div>
    <div class="card">
      <h2>🗂️ Confusion Matrix Heatmap</h2>
      <div id="confWrap"><div class="img-placeholder">Confusion matrix will appear here.</div></div>
    </div>
  </div>

  <div class="card">
    <h2>🏗️ System Architecture & Methodology Summary</h2>
    <table class="tbl">
      <thead><tr><th>Module</th><th>Specification</th></tr></thead>
      <tbody>
        <tr><td>Time-Frequency Frontend</td><td>16 kHz Mono · 30 dB silence trim · 128-band Log-Mel (25 ms Hamming window, 10 ms hop) + Band-wise CMVN</td></tr>
        <tr><td>Multi-Condition Noise Engine</td><td>Balanced injection across 0–20 dB SNR using White, Pink (1/f), Street Traffic, and Multi-Talker Babble</td></tr>
        <tr><td>Spatial CNN Backbone</td><td>4 Cascaded LFLBs (Conv2D 3×3 + BatchNorm + ELU + MaxPool2D) + 1×1 Bottleneck Projection (128 → 64 ch)</td></tr>
        <tr><td>Temporal Prosody Module</td><td>Bidirectional LSTM (128 units/dir = 256 states) + Temporal Global Average Pooling + 30% Dropout</td></tr>
        <tr><td>Speaker-Disjoint Protocol</td><td>LOSO Partitioning: Train = Actors 01–16 · Val = Actors 17–20 · Blind Test = Actors 21–24</td></tr>
      </tbody>
    </table>
  </div>
</div>

<!-- ══════════ TAB 3: TRAIN MODEL ══════════ -->
<div id="tab-train" class="tab-panel">
  <div class="grid2">
    <div class="card">
      <h2>⚙️ Training Configuration</h2>
      <label>Max Epochs</label>
      <input type="number" id="cfgEpochs" value="16" min="5" max="60">
      <label>Patience (Early Stop)</label>
      <input type="number" id="cfgPatience" value="7" min="2" max="20">
      <p style="font-size:.78rem;color:var(--muted);margin-bottom:14px;">
        🖥️ Laptop-Safe CPU Mode · Memory-mapped SSD streaming · Batch Size 32 · OneCycleLR · Est: <b id="estTime">~48–68 min (16 ep)</b>
      </p>
      <div style="display:flex;gap:10px;">
        <button class="btn btn-green" id="startBtn" onclick="startTraining()" style="flex:1;">▶ Start Training</button>
        <button class="btn btn-red" id="stopBtn" onclick="stopTraining()" style="flex:1;" disabled>⏹ Stop</button>
      </div>
    </div>

    <div class="card">
      <h2>📊 Live Training Status</h2>
      <div style="display:flex;align-items:flex-start;margin-bottom:14px;">
        <span class="status-dot dot-idle" id="statusDot" style="margin-top:5px;"></span>
        <span id="statusText" style="font-weight:600;font-size:.88rem;">Idle — ready</span>
      </div>

      <div class="prog-wrap">
        <div class="prog-label"><span>Overall Progress</span><span id="overallPct">0%</span></div>
        <div class="prog-bg"><div class="prog-fill green" id="overallBar" style="width:0%"></div></div>
      </div>

      <div class="prog-wrap" style="margin-top:10px;">
        <div class="prog-label"><span id="epochLabel">Epoch 0 / 0</span><span id="epochPct">0%</span></div>
        <div class="prog-bg"><div class="prog-fill" id="epochBar" style="width:0%"></div></div>
      </div>

      <div class="stat-grid">
        <div class="stat-box"><div class="v" id="stTrLoss">—</div><div class="l">Train Loss</div></div>
        <div class="stat-box"><div class="v" id="stTrAcc">—</div><div class="l">Train Acc</div></div>
        <div class="stat-box"><div class="v" id="stValAcc">—</div><div class="l">Val Acc</div></div>
        <div class="stat-box"><div class="v" id="stBestAcc">—</div><div class="l">Best Val Acc</div></div>
        <div class="stat-box"><div class="v" id="stElapsed">—</div><div class="l">Elapsed</div></div>
        <div class="stat-box"><div class="v" id="stETA">—</div><div class="l">ETA</div></div>
        <div class="stat-box"><div class="v" id="stValLoss">—</div><div class="l">Val Loss</div></div>
        <div class="stat-box"><div class="v" id="stEpoch">—</div><div class="l">Current Epoch</div></div>
      </div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>📉 Live Loss Curve</h2>
      <canvas id="lossChart" height="200"></canvas>
    </div>
    <div class="card">
      <h2>🎯 Live Accuracy Curve</h2>
      <canvas id="accChart" height="200"></canvas>
    </div>
  </div>
</div>

<script>
function showTab(name, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
  if (name === 'results') loadResults();
  if (name === 'train') pollProgress();
}

let SAMPLES = [], currentPath = null, uploadedPath = null, currentMeta = null;

fetch('/api/samples').then(r => r.json()).then(data => {
  SAMPLES = data;
  const sel = document.getElementById('sampleSel');
  sel.innerHTML = '';

  const testGroup = document.createElement('optgroup');
  testGroup.label = '🎯 Unseen Test Speakers (Actors 21–24)';
  const trainGroup = document.createElement('optgroup');
  trainGroup.label = '📚 Train / Val Speakers (Actors 01–20)';

  data.forEach(s => {
    const o = document.createElement('option');
    o.value = s.path;
    o.textContent = `${s.split === 'test' ? '[TEST]' : '[TRAIN/VAL]'} ${s.actor} · ${s.emotion.toUpperCase()} — ${s.filename}`;
    if (s.split === 'test') testGroup.appendChild(o);
    else trainGroup.appendChild(o);
  });

  sel.appendChild(testGroup);
  sel.appendChild(trainGroup);

  const firstTest = data.find(s => s.split === 'test');
  if (firstTest) {
    sel.value = firstTest.path;
    currentPath = firstTest.path;
    currentMeta = firstTest;
  }
});

function onSampleChange() {
  uploadedPath = null;
  document.getElementById('uploadStatus').style.display = 'none';
  currentPath = document.getElementById('sampleSel').value || null;
  currentMeta = SAMPLES.find(s => s.path === currentPath) || null;
  document.getElementById('resultBox').style.display = 'none';
  document.getElementById('compareCard').style.display = 'none';
  document.getElementById('resultPlaceholder').style.display = 'block';
  document.getElementById('audioWrap').style.display = 'none';
}

async function onFileUpload(inp) {
  if (!inp.files.length) return;
  const fd = new FormData();
  fd.append('file', inp.files[0]);
  const st = document.getElementById('uploadStatus');
  st.style.display = 'block';
  st.textContent = 'Uploading WAV…';
  try {
    const r = await fetch('/api/upload', { method: 'POST', body: fd });
    const d = await r.json();
    if (d.error) {
      st.style.color = '#dc2626';
      st.textContent = 'Upload failed: ' + d.error;
      return;
    }
    uploadedPath = d.path;
    currentPath = null;
    currentMeta = { actor: 'Custom Upload', emotion: 'unknown', split: 'custom' };
    st.style.color = '#15803d';
    st.textContent = '✅ Uploaded: ' + d.filename;
  } catch (e) {
    st.style.color = '#dc2626';
    st.textContent = 'Upload failed: ' + e;
  }
}

function getNoiseVal() {
  return document.querySelector('input[name=noise]:checked').value;
}
function getNoiseType() {
  return document.getElementById('noiseTypeSel').value;
}
function emoEmoji(e) {
  return {angry:'😡',happy:'😊',sad:'😢',calm:'😌',
          neutral:'😐',fear:'😨',disgust:'🤢',surprise:'😮'}[e] || '🎙️';
}

async function analyze() {
  const path = uploadedPath || currentPath;
  if (!path) { alert('Please select or upload an audio file first.'); return; }
  const noise = getNoiseVal();
  const noise_type = getNoiseType();

  document.getElementById('analyzeBtn').disabled = true;
  document.getElementById('compareBtn').disabled = true;
  document.getElementById('loadingSpinner').style.display = 'block';
  document.getElementById('resultBox').style.display = 'none';
  document.getElementById('resultPlaceholder').style.display = 'none';

  const audioWrap = document.getElementById('audioWrap');
  const player = document.getElementById('audioPlayer');
  player.src = `/api/audio?path=${encodeURIComponent(path)}&noise=${encodeURIComponent(noise)}&noise_type=${encodeURIComponent(noise_type)}&t=${Date.now()}`;
  document.getElementById('audioLbl').textContent = noise === 'clean' ? 'Clean Studio Audio' : `${noise} dB SNR (${noise_type})`;
  audioWrap.style.display = 'block';

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ path, noise, noise_type })
    });
    const d = await res.json();
    if (d.error) throw new Error(d.error);
    showResult(d);
  } catch (e) {
    alert('Prediction failed: ' + e.message);
  }
  document.getElementById('analyzeBtn').disabled = false;
  document.getElementById('compareBtn').disabled = false;
  document.getElementById('loadingSpinner').style.display = 'none';
}

function showResult(d) {
  document.getElementById('resultPlaceholder').style.display = 'none';
  document.getElementById('resultBox').style.display = 'block';

  const metaNote = currentMeta && currentMeta.emotion !== 'unknown'
    ? `Ground Truth Label: <b>${currentMeta.emotion.toUpperCase()}</b> (${currentMeta.actor} · ${currentMeta.split.toUpperCase()})`
    : 'Custom Recording Analysis';
  document.getElementById('trueLblNote').innerHTML = metaNote;

  const emo = d.predicted_emotion;
  const badge = document.getElementById('emoBadge');
  badge.textContent = emoEmoji(emo) + ' ' + emo;
  badge.className = `emo-badge emo-${emo}`;

  document.getElementById('confVal').textContent = d.confidence.toFixed(1) + '%';
  document.getElementById('envVal').textContent = d.noise_added ? `${d.snr_db} dB (${d.noise_type})` : 'Clean';

  const sorted = Object.entries(d.probabilities).sort((a, b) => b[1] - a[1]);
  const bars = document.getElementById('probBars');
  bars.innerHTML = '';
  sorted.forEach(([e, p]) => {
    bars.innerHTML += `<div class="prob-row">
      <div class="prob-label">${e}</div>
      <div class="prob-bar-wrap"><div class="prob-bar" style="width:${p}%"></div></div>
      <div class="prob-val">${p.toFixed(1)}%</div>
    </div>`;
  });

  const lb = d.latency_breakdown;
  document.getElementById('latFeat').textContent = lb.feature_extraction_ms.toFixed(1) + ' ms';
  document.getElementById('latModel').textContent = lb.model_inference_ms.toFixed(1) + ' ms';
  document.getElementById('latTotal').textContent = lb.total_latency_ms.toFixed(1) + ' ms';
}

async function compareAll() {
  const path = uploadedPath || currentPath;
  if (!path) { alert('Please select or upload an audio file first.'); return; }
  const noise_type = getNoiseType();

  document.getElementById('analyzeBtn').disabled = true;
  document.getElementById('compareBtn').disabled = true;
  document.getElementById('loadingSpinner').style.display = 'block';

  try {
    const res = await fetch('/api/compare', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ path, noise_type })
    });
    const d = await res.json();
    if (d.error) throw new Error(d.error);

    showResult(d.conditions[0]);
    const card = document.getElementById('compareCard');
    card.style.display = 'block';

    const banner = document.getElementById('compareSummary');
    const cleanEmo = d.clean_emotion.toUpperCase();
    banner.className = d.consistency_matches >= 2 ? 'compare-banner' : 'compare-banner warn';
    banner.innerHTML = `Clean baseline prediction: <b>${cleanEmo}</b> · Consistent predictions under noise: <b>${d.consistency_matches}/${d.consistency_total} conditions (${d.consistency_pct}%)</b>`;

    let rows = '';
    d.conditions.forEach(c => {
      const isClean = !c.noise_added;
      const condName = isClean ? '🔇 Clean (∞ dB)' : `🔊 ${c.snr_db} dB SNR`;
      const matched = c.predicted_emotion === d.clean_emotion;
      const matchBadge = isClean
        ? '<span class="pill-ok">Reference</span>'
        : (matched ? '<span class="pill-ok">✅ Match</span>' : '<span class="pill-diff">⚠️ Shifted</span>');
      rows += `<tr>
        <td><b>${condName}</b></td>
        <td style="text-transform:capitalize;">${c.noise_type}</td>
        <td><b>${emoEmoji(c.predicted_emotion)} ${c.predicted_emotion.toUpperCase()}</b></td>
        <td>${c.confidence.toFixed(1)}%</td>
        <td>${matchBadge}</td>
        <td>${c.latency_breakdown.model_inference_ms.toFixed(1)} ms</td>
        <td><button class="btn btn-gray" style="padding:4px 10px;font-size:.76rem;" onclick="playCondition('${c.condition_key}','${c.noise_type}')">▶ Play</button></td>
      </tr>`;
    });
    document.getElementById('compareBody').innerHTML = rows;
  } catch (e) {
    alert('Comparison failed: ' + e.message);
  }
  document.getElementById('analyzeBtn').disabled = false;
  document.getElementById('compareBtn').disabled = false;
  document.getElementById('loadingSpinner').style.display = 'none';
}

function playCondition(condKey, noiseType) {
  const path = uploadedPath || currentPath;
  if (!path) return;
  const audioWrap = document.getElementById('audioWrap');
  const player = document.getElementById('audioPlayer');
  player.src = `/api/audio?path=${encodeURIComponent(path)}&noise=${encodeURIComponent(condKey)}&noise_type=${encodeURIComponent(noiseType)}&t=${Date.now()}`;
  document.getElementById('audioLbl').textContent = condKey === 'clean' ? 'Clean Studio Audio' : `${condKey} dB SNR (${noiseType})`;
  audioWrap.style.display = 'block';
  player.play().catch(() => {});
}

async function loadResults() {
  const d = await fetch('/api/results').then(r => r.json());
  const edge = d.edge_benchmark || {};

  document.getElementById('metricChips').innerHTML = `
    <div class="chip"><div class="val">${(d.accuracy || 0).toFixed(1)}%</div><div class="lbl">Test Accuracy (N=${d.total_test_samples || 0})</div></div>
    <div class="chip"><div class="val">${(d.macro_f1 || 0).toFixed(1)}%</div><div class="lbl">Macro F1-Score</div></div>
    <div class="chip"><div class="val">${(d.weighted_f1 || 0).toFixed(1)}%</div><div class="lbl">Weighted F1-Score</div></div>
    <div class="chip"><div class="val">12.5%</div><div class="lbl">Chance Baseline</div></div>
    <div class="chip"><div class="val">${((edge.parameters || 931976) / 1e6).toFixed(2)}M</div><div class="lbl">Trainable Params</div></div>
    <div class="chip"><div class="val">${(edge.fp32_latency_ms || 17).toFixed(1)} ms</div><div class="lbl">CPU Inference</div></div>
  `;

  document.getElementById('protocolNote').innerHTML =
    `✅ Protocol: <b>${d.protocol || 'Strict LOSO'}</b> · Evaluated Checkpoint Epoch: <b>${d.checkpoint_epoch || '—'}</b> (Val Acc: <b>${d.checkpoint_val_acc || '—'}%</b>)`;
  if (d.evaluated_at) {
    document.getElementById('evalTimePrint').textContent = d.evaluated_at;
  }

  let snrRows = '';
  (d.snr_breakdown || []).forEach(s => {
    snrRows += `<tr>
      <td><b>${s.label}</b></td>
      <td>${s.samples}</td>
      <td><b>${s.accuracy.toFixed(1)}%</b></td>
      <td>${s.macro_f1.toFixed(1)}%</td>
      <td><span class="pill-ok">${s.consistency_vs_clean.toFixed(1)}%</span></td>
    </tr>`;
  });
  document.getElementById('snrBody').innerHTML = snrRows || '<tr><td colspan="5">Run evaluate.py to compute SNR breakdown.</td></tr>';

  if ((d.noise_type_breakdown || []).length) {
    const ntText = d.noise_type_breakdown
      .map(n => `<b>${n.noise_type.toUpperCase()}</b>: ${n.accuracy.toFixed(1)}%`)
      .join(' · ');
    document.getElementById('soundscapeNote').innerHTML = `By Noise Soundscape (0–20 dB): ${ntText}`;
  }

  let edgeRows = `<tr>
    <td><b>Hybrid CNN-BiLSTM (FP32)</b></td>
    <td>${edge.fp32_size_mb || 3.57} MB</td>
    <td><b>${edge.fp32_latency_ms || '—'} ms</b></td>
    <td>${(d.accuracy || 0).toFixed(2)}%</td>
  </tr>`;
  if (edge.int8_supported) {
    edgeRows += `<tr>
      <td><b>Hybrid CNN-BiLSTM (Dynamic INT8)</b></td>
      <td>${edge.int8_size_mb} MB</td>
      <td><b>${edge.int8_latency_ms} ms</b></td>
      <td>${edge.int8_accuracy}%</td>
    </tr>`;
  }
  document.getElementById('edgeBody').innerHTML = edgeRows;

  let rows = '';
  (d.per_class || []).forEach(r => {
    const barW = Math.round(r.f1);
    rows += `<tr>
      <td><b>${emoEmoji(r.emotion)} ${r.emotion}</b></td>
      <td>${r.precision.toFixed(1)}%</td>
      <td>${r.recall.toFixed(1)}%</td>
      <td><b>${r.f1.toFixed(1)}%</b></td>
      <td><div class="f1-bar" style="width:${barW}px"></div></td>
      <td>${r.support}</td>
    </tr>`;
  });
  document.getElementById('classBody').innerHTML = rows || '<tr><td colspan="6">Run evaluate.py first</td></tr>';

  if (d.snr_chart_b64) document.getElementById('snrImgWrap').innerHTML = `<img class="result-img" src="${d.snr_chart_b64}">`;
  if (d.f1_chart_b64) document.getElementById('f1ImgWrap').innerHTML = `<img class="result-img" src="${d.f1_chart_b64}">`;
  if (d.curves_b64) document.getElementById('curvesWrap').innerHTML = `<img class="result-img" src="${d.curves_b64}">`;
  if (d.confusion_b64) document.getElementById('confWrap').innerHTML = `<img class="result-img" src="${d.confusion_b64}">`;
}

let pollingTimer = null;
function updateEst() {
  const ep = parseInt(document.getElementById('cfgEpochs').value) || 16;
  document.getElementById('estTime').textContent = `~${Math.round(ep * 3.8)}–${Math.round(ep * 4.5)} min (${ep} ep)`;
}
document.getElementById('cfgEpochs').addEventListener('input', updateEst);

async function startTraining() {
  const epochs = parseInt(document.getElementById('cfgEpochs').value) || 16;
  const patience = parseInt(document.getElementById('cfgPatience').value) || 7;
  const r = await fetch('/api/start_training', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ epochs, patience })
  });
  const d = await r.json();
  if (d.error) { alert(d.error); return; }
  document.getElementById('startBtn').disabled = true;
  document.getElementById('stopBtn').disabled = false;
  startPolling();
}

async function stopTraining() {
  await fetch('/api/stop_training', { method: 'POST' });
  document.getElementById('startBtn').disabled = false;
  document.getElementById('stopBtn').disabled = true;
  clearInterval(pollingTimer);
  pollingTimer = null;
}

function startPolling() {
  if (pollingTimer) clearInterval(pollingTimer);
  pollingTimer = setInterval(pollProgress, 2000);
}

const lossCtx = document.getElementById('lossChart').getContext('2d');
const accCtx = document.getElementById('accChart').getContext('2d');

function drawChart(ctx, labels, datasets) {
  const canvas = ctx.canvas;
  const W = canvas.offsetWidth || 420, H = 200;
  canvas.width = W; canvas.height = H;
  ctx.clearRect(0, 0, W, H);
  const pad = {t:22, r:20, b:30, l:45};
  const cW = W - pad.l - pad.r, cH = H - pad.t - pad.b;
  if (!labels.length) return;

  ctx.fillStyle = '#f8fafc';
  ctx.fillRect(0, 0, W, H);
  let mn = Infinity, mx = -Infinity;
  datasets.forEach(ds => ds.data.forEach(v => { if (v < mn) mn = v; if (v > mx) mx = v; }));
  if (mn === mx) { mn -= 1; mx += 1; }
  const range = mx - mn;

  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + cH * (1 - i / 4);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + cW, y); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.font = '10px sans-serif'; ctx.textAlign = 'right';
    ctx.fillText((mn + range * i / 4).toFixed(1), pad.l - 4, y + 3);
  }

  ctx.fillStyle = '#94a3b8'; ctx.font = '10px sans-serif'; ctx.textAlign = 'center';
  labels.forEach((l, i) => {
    const x = pad.l + cW * i / Math.max(labels.length - 1, 1);
    ctx.fillText(l, x, H - 8);
  });

  const colors = ['#2563eb', '#ea580c'];
  datasets.forEach((ds, di) => {
    ctx.strokeStyle = colors[di % 2];
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ds.data.forEach((v, i) => {
      const x = pad.l + cW * i / Math.max(ds.data.length - 1, 1);
      const y = pad.t + cH * (1 - (v - mn) / range);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = colors[di % 2];
    ctx.fillRect(pad.l + di * 105, 5, 10, 10);
    ctx.fillStyle = '#334155'; ctx.font = '10px sans-serif'; ctx.textAlign = 'left';
    ctx.fillText(ds.label, pad.l + di * 105 + 14, 14);
  });
}

async function pollProgress() {
  const d = await fetch('/api/training_status').then(r => r.json());
  const dot = document.getElementById('statusDot');
  const stxt = document.getElementById('statusText');

  if (d.status === 'training') {
    dot.className = 'status-dot dot-train';
    stxt.textContent = `Training in progress… Epoch ${d.epoch}/${d.total_epochs} (Batch ${d.batch}/${d.total_batches})`;
    document.getElementById('startBtn').disabled = true;
    document.getElementById('stopBtn').disabled = false;
    if (!pollingTimer) startPolling();
  } else if (d.status === 'done') {
    dot.className = 'status-dot dot-done';
    stxt.innerHTML = `✅ <b>Training Complete!</b><br><span style="font-size:.78rem;font-weight:400;color:#475569;">${d.stop_reason || 'Best Val Acc: ' + d.best_val_acc + '%'}</span>`;
    clearInterval(pollingTimer); pollingTimer = null;
    document.getElementById('startBtn').disabled = false;
    document.getElementById('stopBtn').disabled = true;
    loadResults();
  } else {
    dot.className = 'status-dot dot-idle';
    stxt.textContent = 'Idle — ready to train';
    document.getElementById('startBtn').disabled = false;
    document.getElementById('stopBtn').disabled = true;
  }

  document.getElementById('overallBar').style.width = (d.overall_pct || 0) + '%';
  document.getElementById('overallPct').textContent = (d.overall_pct || 0) + '%';
  document.getElementById('epochBar').style.width = (d.epoch_pct || 0) + '%';
  document.getElementById('epochPct').textContent = (d.epoch_pct || 0) + '%';
  document.getElementById('epochLabel').textContent = `Epoch ${d.epoch || 0} / ${d.total_epochs || 0}`;

  document.getElementById('stTrLoss').textContent = d.train_loss || '—';
  document.getElementById('stTrAcc').textContent = d.train_acc ? d.train_acc + '%' : '—';
  document.getElementById('stValAcc').textContent = d.val_acc ? d.val_acc + '%' : '—';
  document.getElementById('stBestAcc').textContent = d.best_val_acc ? d.best_val_acc + '%' : '—';
  document.getElementById('stElapsed').textContent = d.elapsed_min ? d.elapsed_min + ' min' : '—';
  document.getElementById('stETA').textContent = d.eta_min !== undefined ? d.eta_min + ' min' : '—';
  document.getElementById('stValLoss').textContent = d.val_loss || '—';
  document.getElementById('stEpoch').textContent = d.epoch && d.total_epochs ? `${d.epoch}/${d.total_epochs}` : '—';

  const h = d.history || {};
  if ((h.train_loss || []).length >= 2) {
    const labels = h.train_loss.map((_, i) => String(i + 1));
    drawChart(lossCtx, labels, [
      { label: 'Train Loss', data: h.train_loss },
      { label: 'Val Loss', data: h.val_loss || [] }
    ]);
    drawChart(accCtx, labels, [
      { label: 'Train Acc', data: h.train_acc || [] },
      { label: 'Val Acc', data: h.val_acc || [] }
    ]);
  }
}

loadResults();
pollProgress();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", HTML.encode("utf-8"))

        elif parsed.path == "/api/samples":
            samples = []
            for wav in sorted(config.RAW_DATA_DIR.glob("**/*.wav")):
                parts = wav.stem.split("-")
                if len(parts) < 7:
                    continue
                ec = parts[2]
                ai = int(parts[6])
                emo = config.RAVDESS_CODE_TO_EMOTION.get(ec, "unknown")
                split = "test" if ai in config.TEST_ACTORS else "train"
                samples.append({
                    "path": str(wav),
                    "filename": wav.name,
                    "actor": f"Actor {ai:02d}",
                    "actor_id": ai,
                    "emotion": emo,
                    "split": split,
                })
            # Put test actors (21-24) first cleanly
            samples.sort(key=lambda s: (0 if s["split"] == "test" else 1, s["actor_id"], s["filename"]))
            self._send(200, "application/json", json.dumps(samples).encode("utf-8"))

        elif parsed.path == "/api/audio":
            params = parse_qs(parsed.query)
            ap = params.get("path", [None])[0]
            nval = params.get("noise", ["clean"])[0]
            ntype = params.get("noise_type", ["auto"])[0]
            if not ap or not Path(ap).exists():
                self._send(404, "text/plain", b"Audio file not found")
                return
            add_noise = nval != "clean"
            snr = float(nval) if add_noise else 999.0
            nt_arg = None if ntype == "auto" else ntype
            seed = deterministic_clip_seed(Path(ap).name, snr, nt_arg) if add_noise else None
            if add_noise and nt_arg is None:
                nt_arg = NOISE_TYPE_NAMES[seed % len(NOISE_TYPE_NAMES)]
            arr, _ = load_and_preprocess_audio(
                ap, augment=add_noise, snr_db=snr, noise_type_idx=nt_arg if add_noise else None, seed=seed
            )
            buf = io.BytesIO()
            sf.write(buf, arr, config.SAMPLE_RATE, format="WAV")
            wav_bytes = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(wav_bytes)

        elif parsed.path == "/api/results":
            rep = _read_results_summary()
            self._send(200, "application/json", json.dumps(rep).encode("utf-8"))

        elif parsed.path == "/api/training_status":
            self._send(200, "application/json", json.dumps(_read_progress()).encode("utf-8"))

        else:
            self._send(404, "text/plain", b"Not found")

    def do_POST(self):
        global _training_proc
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length > 0 else b""

        try:
            if self.path == "/api/predict":
                data = json.loads(body.decode("utf-8"))
                path = data.get("path")
                noise = data.get("noise", "clean")
                ntype = data.get("noise_type", "auto")
                add = noise != "clean"
                snr = float(noise) if add else 15.0
                res = predict_emotion_from_audio(
                    path,
                    model=get_latest_model(),
                    add_noise=add,
                    snr_db=snr,
                    noise_type=None if ntype == "auto" else ntype,
                )
                self._send(200, "application/json", json.dumps(res).encode("utf-8"))

            elif self.path == "/api/compare":
                data = json.loads(body.decode("utf-8"))
                path = data.get("path")
                ntype = data.get("noise_type", "auto")
                res = compare_all_noise_conditions(
                    path,
                    model=get_latest_model(),
                    noise_type=None if ntype == "auto" else ntype,
                )
                self._send(200, "application/json", json.dumps(res).encode("utf-8"))

            elif self.path == "/api/upload":
                ctype = self.headers.get("Content-Type", "")
                filename, file_bytes = parse_multipart_upload(body, ctype)
                if not filename or file_bytes is None:
                    self._send(400, "application/json", json.dumps({"error": "No file payload found"}).encode("utf-8"))
                    return
                suffix = Path(filename).suffix or ".wav"
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=config.PROCESSED_DATA_DIR)
                tmp.write(file_bytes)
                tmp.close()
                self._send(200, "application/json", json.dumps({"path": tmp.name, "filename": filename}).encode("utf-8"))

            elif self.path == "/api/start_training":
                with _training_lock:
                    if _training_proc and _training_proc.poll() is None:
                        self._send(200, "application/json", json.dumps({"error": "Training already running"}).encode("utf-8"))
                        return
                    data = json.loads(body.decode("utf-8")) if body else {}
                    ep = int(data.get("epochs", 16))
                    pat = int(data.get("patience", 7))
                    cmd = [
                        sys.executable,
                        "-c",
                        f"import sys; sys.path.insert(0, {repr(str(PROJECT_ROOT))}); "
                        f"from src.train import train_model; "
                        f"train_model(max_epochs={ep}, patience={pat})",
                    ]
                    _training_proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))
                self._send(200, "application/json", json.dumps({"ok": True}).encode("utf-8"))

            elif self.path == "/api/stop_training":
                with _training_lock:
                    if _training_proc and _training_proc.poll() is None:
                        _training_proc.terminate()
                        _training_proc = None
                _write_progress_payload(_default_idle_progress())
                self._send(200, "application/json", json.dumps({"ok": True}).encode("utf-8"))

            else:
                self._send(404, "text/plain", b"Not found")
        except Exception as exc:
            self._send(500, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))

    def _send(self, code: int, ctype: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run_server(port: int = 8080, open_browser: bool = False):
    _ensure_clean_progress_on_startup()
    print("Loading initial model weights for dashboard...")
    _ = get_latest_model()
    print("Model ready!")
    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print("=" * 65)
    print("🚀 NOISE-ROBUST SER INTERACTIVE WEB DASHBOARD IS RUNNING!")
    print(f"👉 Local Access URL: http://127.0.0.1:{port}  (or http://localhost:{port})")
    print("   Tabs: 🎯 Live Demo | 📊 Results & Export PDF | 🏋️ Train Model")
    print("=" * 65)
    if open_browser:
        import webbrowser
        threading.Timer(0.5, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
        httpd.server_close()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--open", action="store_true", help="Open browser after server starts")
    args = p.parse_args()
    run_server(port=args.port, open_browser=args.open)
