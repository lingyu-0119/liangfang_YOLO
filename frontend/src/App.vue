<template>
  <div class="page">
    <header class="hero">
      <div>
        <p class="eyebrow">YOLO + A4 视觉标定 + 快递柜格口推荐</p>
        <h1>智能快递尺寸测量系统</h1>
        <p class="subtitle">
          上传包含 A4 纸与快递盒的图片，系统自动识别目标、测量长宽、预测高度，并推荐合适快递柜格口。
        </p>

        <div class="badges">
          <span>目标检测</span>
          <span>A4 标定</span>
          <span>轮廓精修</span>
          <span>高度预测</span>
          <span>格口判断</span>
        </div>
      </div>

      <div class="status-card">
        <span class="dot" :class="{ ok: health?.ok }"></span>
        <div>
          <strong>后端状态</strong>
          <p>{{ health?.ok ? "运行正常" : "未连接" }}</p>
        </div>
      </div>
    </header>

    <section class="kpi-grid">
      <div class="kpi">
        <span>长度</span>
        <strong>{{ result?.box?.long_cm ? result.box.long_cm + " cm" : "--" }}</strong>
        <p>基于 A4 比例换算</p>
      </div>

      <div class="kpi">
        <span>宽度</span>
        <strong>{{ result?.box?.short_cm ? result.box.short_cm + " cm" : "--" }}</strong>
        <p>结合轮廓精修</p>
      </div>

      <div class="kpi">
        <span>高度</span>
        <strong>{{ result?.box?.height_cm ? result.box.height_cm + " cm" : "--" }}</strong>
        <p>样本库加权预测</p>
      </div>

      <div class="kpi">
        <span>推荐格口</span>
        <strong>{{ result?.slot || "--" }}</strong>
        <p>小 / 中 / 大格口</p>
      </div>
    </section>

    <main class="layout">
      <section class="card input-card">
        <div class="card-title">
          <h2>图片上传</h2>
          <p>请上传同时包含 A4 纸和快递盒的图片</p>
        </div>

        <label class="upload-box">
          <input type="file" accept="image/*" @change="handleFileChange" />
          <div v-if="previewUrl" class="preview-wrap">
            <img :src="previewUrl" />
          </div>
          <div v-else class="upload-empty">
            <div class="upload-icon">+</div>
            <p>点击选择图片</p>
            <span>支持 jpg / png / jpeg</span>
          </div>
        </label>

        <div class="actions">
          <button class="primary" :disabled="!file || loading" @click="handleMeasure">
            {{ loading ? "测量中..." : "开始测量" }}
          </button>

          <button :disabled="!file || loading" @click="handleAddSample">
            添加为样本
          </button>
        </div>

        <div class="sample-form">
          <h3>已知样本尺寸</h3>
          <div class="form-row">
            <label>
              长度 cm
              <input v-model.number="sampleForm.length" type="number" />
            </label>
            <label>
              宽度 cm
              <input v-model.number="sampleForm.width" type="number" />
            </label>
            <label>
              高度 cm
              <input v-model.number="sampleForm.height" type="number" />
            </label>
          </div>
        </div>
      </section>

      <section class="card result-card">
        <div class="card-title">
          <h2>检测结果</h2>
          <p>{{ message }}</p>
        </div>

        <div class="result-image">
          <img v-if="resultImage" :src="resultImage" />
          <div v-else class="empty-result">
            等待检测结果
          </div>
        </div>

        <div v-if="result?.ok" class="detail-grid">
          <div class="detail">
            <span>A4 纸</span>
            <strong>{{ result.a4.long_cm }} × {{ result.a4.short_cm }} cm</strong>
          </div>

          <div class="detail">
            <span>快递盒平面尺寸</span>
            <strong>{{ result.box.long_cm }} × {{ result.box.short_cm }} cm</strong>
          </div>

          <div class="detail">
            <span>预测高度</span>
            <strong>{{ result.box.height_cm ? result.box.height_cm + " cm" : "样本不足" }}</strong>
          </div>

          <div class="detail">
            <span>格口判断</span>
            <strong class="slot">{{ result.slot || "暂无判断" }}</strong>
          </div>
        </div>

        <div v-if="result?.refs?.length" class="refs">
          <h3>参考样本</h3>
          <div v-for="(ref, index) in result.refs" :key="index" class="ref-item">
            <span>#{{ index + 1 }}</span>
            <strong>
              {{ toCm(ref.length_mm) }} × {{ toCm(ref.width_mm) }} × {{ toCm(ref.height_mm) }} cm
            </strong>
            <em>距离 {{ ref.distance }}</em>
          </div>
        </div>
      </section>
    </main>

    <section class="card samples-card">
      <div class="card-title row-title">
        <div>
          <h2>样本库</h2>
          <p>用于高度预测。样本越丰富，高度预测越稳定。</p>
        </div>

        <button class="danger" @click="handleClearSamples">清空样本库</button>
      </div>

      <div v-if="samples.length" class="samples-grid">
        <div v-for="(s, index) in samples" :key="index" class="sample-item">
          <span>#{{ index + 1 }}</span>
          <strong>{{ toCm(s.length_mm) }} × {{ toCm(s.width_mm) }} × {{ toCm(s.height_mm) }} cm</strong>
        </div>
      </div>

      <div v-else class="empty-samples">
        暂无样本。建议先添加 3-8 个不同尺寸样本。
      </div>
    </section>

    <section class="card camera-card">
      <div class="card-title row-title">
        <div>
          <h2>摄像头实时测量</h2>
          <p>调用浏览器摄像头截取画面，并发送到后端完成检测。</p>
        </div>

        <div class="actions compact-actions">
          <button @click="startCamera">开启摄像头</button>
          <button @click="captureFrame" :disabled="!cameraReady">截取并测量</button>
          <button class="danger" @click="stopCamera">关闭</button>
        </div>
      </div>

      <div class="camera-box">
        <video ref="videoRef" autoplay playsinline></video>
        <canvas ref="canvasRef" style="display:none;"></canvas>
      </div>
    </section>
  </div>
</template>

<script setup>
import { onMounted, ref } from "vue";
import {
  measureImage,
  addSample,
  getSamples,
  clearSamples,
  getHealth,
} from "./api";

const file = ref(null);
const previewUrl = ref("");
const result = ref(null);
const resultImage = ref("");
const loading = ref(false);
const message = ref("请上传图片并开始测量");
const samples = ref([]);
const health = ref(null);

const videoRef = ref(null);
const canvasRef = ref(null);
const cameraStream = ref(null);
const cameraReady = ref(false);

const sampleForm = ref({
  length: 23.0,
  width: 17.0,
  height: 6.0,
});

function toCm(mm) {
  return (Number(mm) / 10).toFixed(1);
}

function base64ToImage(base64) {
  return `data:image/jpeg;base64,${base64}`;
}

function handleFileChange(e) {
  const selected = e.target.files[0];

  if (!selected) return;

  file.value = selected;
  previewUrl.value = URL.createObjectURL(selected);
  result.value = null;
  resultImage.value = "";
  message.value = "图片已选择，可以开始测量";
}

async function handleMeasure() {
  if (!file.value) return;

  loading.value = true;
  message.value = "正在检测，请稍候...";

  try {
    const data = await measureImage(file.value);

    result.value = data;
    resultImage.value = data.image ? base64ToImage(data.image) : "";

    message.value = data.ok ? "检测成功" : data.message;
  } catch (err) {
    message.value = "请求失败，请检查后端是否启动";
    console.error(err);
  } finally {
    loading.value = false;
  }
}

async function handleAddSample() {
  if (!file.value) return;

  loading.value = true;
  message.value = "正在添加样本...";

  try {
    const data = await addSample(
      file.value,
      sampleForm.value.length,
      sampleForm.value.width,
      sampleForm.value.height
    );

    message.value = data.message;
    resultImage.value = data.image ? base64ToImage(data.image) : resultImage.value;

    await loadSamples();
  } catch (err) {
    message.value = "添加样本失败";
    console.error(err);
  } finally {
    loading.value = false;
  }
}

async function loadSamples() {
  try {
    const data = await getSamples();
    samples.value = data.samples || [];
  } catch (err) {
    samples.value = [];
  }
}

async function handleClearSamples() {
  try {
    await clearSamples();
    await loadSamples();
    message.value = "样本库已清空";
  } catch (err) {
    message.value = "清空样本库失败";
  }
}

async function loadHealth() {
  try {
    health.value = await getHealth();
  } catch (err) {
    health.value = { ok: false };
  }
}

async function startCamera() {
  try {
    cameraStream.value = await navigator.mediaDevices.getUserMedia({
      video: true,
      audio: false,
    });

    videoRef.value.srcObject = cameraStream.value;
    cameraReady.value = true;
  } catch (err) {
    message.value = "无法打开摄像头";
  }
}

function stopCamera() {
  if (cameraStream.value) {
    cameraStream.value.getTracks().forEach((track) => track.stop());
  }

  cameraReady.value = false;
  cameraStream.value = null;
}

function captureFrame() {
  const video = videoRef.value;
  const canvas = canvasRef.value;

  if (!video || !canvas) return;

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob(async (blob) => {
    if (!blob) return;

    const capturedFile = new File([blob], "camera-frame.jpg", {
      type: "image/jpeg",
    });

    file.value = capturedFile;
    previewUrl.value = URL.createObjectURL(capturedFile);

    await handleMeasure();
  }, "image/jpeg", 0.92);
}

onMounted(async () => {
  await loadHealth();
  await loadSamples();
});
</script>