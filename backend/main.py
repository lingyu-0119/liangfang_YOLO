from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from PIL import Image
from io import BytesIO
import asyncio
import time
import uvicorn

from config import MODEL_PATH
from detector import YOLODetector
from measurement import measure_image
from samples import clear_samples, add_sample_record
from utils import image_to_base64, mm_to_cm
from camera import camera_manager

app = FastAPI(title="智能快递尺寸测量系统")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = YOLODetector(MODEL_PATH)


def read_image(file_bytes):
    return Image.open(BytesIO(file_bytes)).convert("RGB")

@app.get("/api/camera/start")
def start_camera(source: int = 1):
    ok, message = camera_manager.start(detector, camera_source=source)
    return {"ok": ok, "message": message}


@app.get("/api/camera/stop")
def stop_camera():
    ok, message = camera_manager.stop()
    return {"ok": ok, "message": message}


@app.get("/api/camera/frame")
def camera_frame():
    return camera_manager.get_frame()

@app.get("/", response_class=HTMLResponse)
def index():
    return """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>智能快递尺寸测量系统</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<style>
:root{
  --bg:#020617;
  --panel:#0f172a;
  --card:#1e293b;
  --line:#334155;
  --text:#f8fafc;
  --muted:#94a3b8;
  --blue:#2563eb;
  --green:#22c55e;
  --red:#ef4444;
}
*{box-sizing:border-box}
body{
  margin:0;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;
  background:linear-gradient(135deg,#020617,#0f172a);
  color:var(--text);
}
.header{
  padding:22px 34px;
  border-bottom:1px solid var(--line);
  background:rgba(15,23,42,.95);
}
.header h1{
  margin:0;
  font-size:24px;
}
.header p{
  margin:6px 0 0;
  color:var(--muted);
}
.container{
  display:grid;
  grid-template-columns:360px 1fr;
  gap:20px;
  padding:20px;
  min-height:calc(100vh - 90px);
}
.left{
  display:flex;
  flex-direction:column;
  gap:16px;
}
.card{
  background:rgba(30,41,59,.9);
  border:1px solid var(--line);
  border-radius:20px;
  padding:20px;
  box-shadow:0 18px 50px rgba(0,0,0,.28);
}
.title{
  font-size:14px;
  color:var(--muted);
  margin-bottom:12px;
  letter-spacing:.04em;
}
.upload{
  width:100%;
  min-height:136px;
  border:2px dashed #475569;
  border-radius:18px;
  padding:22px 18px;
  text-align:center;
  cursor:pointer;
  background:rgba(15,23,42,.55);
  display:flex;
  flex-direction:column;
  align-items:center;
  justify-content:center;
}
.upload:hover{
  border-color:var(--blue);
  background:rgba(37,99,235,.1);
}
.upload strong{
  margin-bottom:8px;
}
.upload span{
  color:var(--muted);
  font-size:13px;
}
input[type=file]{display:none}
.preview-box{
  width:100%;
  aspect-ratio:4 / 3;
  border-radius:16px;
  background:#020617;
  border:1px solid var(--line);
  margin-top:14px;
  display:none;
  overflow:hidden;
  align-items:center;
  justify-content:center;
}
.preview-box img{
  width:100%;
  height:100%;
  object-fit:contain;
  display:block;
}
.btn{
  width:100%;
  border:0;
  border-radius:14px;
  padding:13px 16px;
  color:white;
  font-weight:700;
  cursor:pointer;
  margin-top:10px;
}
.btn.primary{background:linear-gradient(135deg,#2563eb,#1d4ed8)}
.btn.green{background:linear-gradient(135deg,#16a34a,#15803d)}
.btn.red{background:linear-gradient(135deg,#ef4444,#b91c1c)}
.btn:hover{filter:brightness(1.08)}
.btn:disabled{
  opacity:.55;
  cursor:not-allowed;
  filter:none;
}
.grid{
  display:grid;
  grid-template-columns:repeat(4,1fr);
  gap:12px;
  margin-bottom:18px;
}
.kpi{
  background:rgba(15,23,42,.75);
  border:1px solid var(--line);
  border-radius:16px;
  padding:16px;
}
.kpi label{
  color:var(--muted);
  font-size:13px;
}
.kpi div{
  margin-top:8px;
  font-size:24px;
  font-weight:800;
}
.viewer{
  min-height:560px;
  display:flex;
  align-items:center;
  justify-content:center;
  background:radial-gradient(circle,#1e293b,#020617);
  border-radius:20px;
  border:1px solid var(--line);
  overflow:hidden;
}
.viewer img{
  max-width:100%;
  max-height:72vh;
  display:none;
  object-fit:contain;
}
.empty{
  color:var(--muted);
  text-align:center;
}
.msg{
  margin-top:12px;
  color:var(--muted);
  line-height:1.6;
}
.form-row{
  display:grid;
  grid-template-columns:1fr 1fr 1fr;
  gap:10px;
}
.form-row input{
  width:100%;
  padding:11px;
  border-radius:12px;
  border:1px solid var(--line);
  background:#020617;
  color:white;
}
.badge{
  display:inline-block;
  padding:5px 10px;
  border-radius:999px;
  background:rgba(34,197,94,.12);
  color:#86efac;
  font-size:13px;
  margin-top:8px;
}
.loading{
  display:none;
  color:#93c5fd;
  font-weight:700;
  margin-top:10px;
}
@media(max-width:900px){
  .container{grid-template-columns:1fr}
  .grid{grid-template-columns:repeat(2,1fr)}
}
</style>
</head>
<body>
<div class="header">
  <h1>智能快递尺寸测量系统</h1>
  <p>保留完整 YOLO + 多算法边缘精修；修复旧图覆盖新图的问题。</p>
</div>

<div class="container">
  <div class="left">
    <div class="card">
      <div class="title">图像输入</div>
      <label class="upload" for="file">
        <strong>点击上传图片</strong>
        <span>支持 JPG / PNG / WebP</span>
      </label>
      <input type="file" id="file" accept="image/*">
      <div class="preview-box" id="previewBox">
        <img id="preview">
      </div>
      <button id="measureBtn" class="btn primary" onclick="measure()">开始测量</button>
      <div id="loading" class="loading">正在运行完整算法，请稍候...</div>
      <div id="msg" class="msg"></div>
    </div>

    <div class="card">
      <div class="title">添加高度样本</div>
      <div class="form-row">
        <input id="len" value="23" placeholder="长度 cm">
        <input id="wid" value="17" placeholder="宽度 cm">
        <input id="hei" value="6" placeholder="高度 cm">
      </div>
      <button class="btn green" onclick="addSample()">添加样本</button>
      <button class="btn red" onclick="clearSamples()">清空样本</button>
      <div id="msg2" class="msg"></div>
    </div>
  </div>

  <div class="card">
    <div class="grid">
      <div class="kpi"><label>长度</label><div id="l">--</div></div>
      <div class="kpi"><label>宽度</label><div id="w">--</div></div>
      <div class="kpi"><label>高度</label><div id="h">--</div></div>
      <div class="kpi"><label>格口</label><div id="s">--</div></div>
    </div>
    <div class="viewer">
      <div id="empty" class="empty">
        <h2>等待图像上传</h2>
        <p>检测结果会显示在这里。</p>
      </div>
      <img id="img">
    </div>
    <div class="badge">黄色框：A4 边缘　蓝色框：盒子边缘</div>
  </div>
</div>

<script>
let currentRequestId = 0;
let currentPreviewUrl = null;

const fileInput = document.getElementById("file");
const preview = document.getElementById("preview");
const previewBox = document.getElementById("previewBox");
const resultImg = document.getElementById("img");
const empty = document.getElementById("empty");
const loading = document.getElementById("loading");
const measureBtn = document.getElementById("measureBtn");

function resetResult(){
  resultImg.removeAttribute("src");
  resultImg.style.display = "none";
  empty.style.display = "block";

  document.getElementById("l").innerText = "--";
  document.getElementById("w").innerText = "--";
  document.getElementById("h").innerText = "--";
  document.getElementById("s").innerText = "--";
  document.getElementById("msg").innerText = "";
}

fileInput.addEventListener("change", () => {
  const f = fileInput.files[0];
  if (!f) return;

  currentRequestId++;

  if (currentPreviewUrl) {
    URL.revokeObjectURL(currentPreviewUrl);
  }

  currentPreviewUrl = URL.createObjectURL(f);
  preview.src = currentPreviewUrl;
  previewBox.style.display = "flex";

  resetResult();
  loading.style.display = "none";
  measureBtn.disabled = false;
});

async function measure(){
  const f = fileInput.files[0];
  if(!f){
    alert("请先选择图片");
    return;
  }

  const requestId = ++currentRequestId;

  resetResult();
  loading.style.display = "block";
  measureBtn.disabled = true;
  document.getElementById("msg").innerText = "正在处理当前图片...";

  const fd = new FormData();
  fd.append("file", f);

  try{
    const r = await fetch("/api/measure?t=" + Date.now(), {
      method:"POST",
      body:fd,
      cache:"no-store"
    });

    const d = await r.json();

    if(requestId !== currentRequestId){
      return;
    }

    document.getElementById("msg").innerText = d.message || "";

    if(d.image){
      resultImg.src = "data:image/jpeg;base64," + d.image + "#t=" + Date.now();
      resultImg.style.display = "block";
      empty.style.display = "none";
    }

    if(d.ok){
      document.getElementById("l").innerText = d.box.long_cm + " cm";
      document.getElementById("w").innerText = d.box.short_cm + " cm";
      document.getElementById("h").innerText = d.box.height_cm ? d.box.height_cm + " cm" : "样本不足";
      document.getElementById("s").innerText = d.slot || "--";
    }
  }catch(e){
    if(requestId === currentRequestId){
      document.getElementById("msg").innerText = "请求失败：" + e;
    }
  }finally{
    if(requestId === currentRequestId){
      loading.style.display = "none";
      measureBtn.disabled = false;
    }
  }
}

async function addSample(){
  const f = fileInput.files[0];
  if(!f){
    alert("请先选择图片");
    return;
  }

  const fd = new FormData();
  fd.append("file", f);
  fd.append("length_cm", document.getElementById("len").value);
  fd.append("width_cm", document.getElementById("wid").value);
  fd.append("height_cm", document.getElementById("hei").value);

  const r = await fetch("/api/samples?t=" + Date.now(), {
    method:"POST",
    body:fd,
    cache:"no-store"
  });

  const d = await r.json();
  document.getElementById("msg2").innerText = d.message;
}

async function clearSamples(){
  const r = await fetch("/api/samples?t=" + Date.now(), {
    method:"DELETE",
    cache:"no-store"
  });

  const d = await r.json();
  document.getElementById("msg2").innerText = d.message;
}
</script>
</body>
</html>
"""


@app.post("/api/measure")
async def measure(file: UploadFile = File(...)):
    start = time.time()
    img = read_image(await file.read())

    # 不删算法，只把耗时计算放到线程里，避免 FastAPI 主事件循环被卡死
    result = await asyncio.to_thread(measure_image, img, detector)

    cost_ms = int((time.time() - start) * 1000)

    if not result["ok"]:
        return {
            "ok": False,
            "message": f'{result["message"]}，耗时 {cost_ms} ms',
            "image": image_to_base64(result["image"]),
            "ts": time.time(),
        }

    return {
        "ok": True,
        "message": f'{result["message"]}，耗时 {cost_ms} ms',
        "image": image_to_base64(result["image"]),
        "box": {
            "long_cm": mm_to_cm(result["box_long_mm"]),
            "short_cm": mm_to_cm(result["box_short_mm"]),
            "height_cm": (
                mm_to_cm(result["pred_height_mm"])
                if result["pred_height_mm"] else None
            ),
        },
        "slot": result["slot"],
        "debug": result.get("debug", {}),
        "ts": time.time(),
    }


@app.post("/api/samples")
async def add_sample(
    file: UploadFile = File(...),
    length_cm: float = Form(...),
    width_cm: float = Form(...),
    height_cm: float = Form(...),
):
    img = read_image(await file.read())

    # 添加样本也保留完整算法
    result = await asyncio.to_thread(measure_image, img, detector)

    if not result["ok"]:
        return {"ok": False, "message": result["message"]}

    add_sample_record(
        length_mm=length_cm * 10,
        width_mm=width_cm * 10,
        height_mm=height_cm * 10,
        features=result["features"],
    )

    return {"ok": True, "message": "样本添加成功"}


@app.delete("/api/samples")
def clear():
    clear_samples()
    return {"ok": True, "message": "样本库已清空"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)