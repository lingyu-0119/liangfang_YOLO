import axios from "axios";

const API_BASE = "http://127.0.0.1:8000";

export async function measureImage(file) {
  const formData = new FormData();
  formData.append("file", file);

  const res = await axios.post(`${API_BASE}/api/measure`, formData, {
    headers: {
      "Content-Type": "multipart/form-data",
    },
  });

  return res.data;
}

export async function addSample(file, lengthCm, widthCm, heightCm) {
  const formData = new FormData();

  formData.append("file", file);
  formData.append("length_cm", lengthCm);
  formData.append("width_cm", widthCm);
  formData.append("height_cm", heightCm);

  const res = await axios.post(`${API_BASE}/api/samples`, formData, {
    headers: {
      "Content-Type": "multipart/form-data",
    },
  });

  return res.data;
}

export async function getSamples() {
  const res = await axios.get(`${API_BASE}/api/samples`);
  return res.data;
}

export async function clearSamples() {
  const res = await axios.delete(`${API_BASE}/api/samples`);
  return res.data;
}

export async function getHealth() {
  const res = await axios.get(`${API_BASE}/api/health`);
  return res.data;
}