const statusEl = document.getElementById("status");
const fileInput = document.getElementById("fileInput");
const btnUploadPredict = document.getElementById("btnUploadPredict");
const btnRecordStart = document.getElementById("btnRecordStart");
const btnRecordStop = document.getElementById("btnRecordStop");
const btnSampleHC = document.getElementById("btnSampleHC");
const btnSamplePD = document.getElementById("btnSamplePD");

let mediaStream = null;
let audioContext = null;
let scriptNode = null;
let recordedChunks = [];
let recordStartTs = 0;

const TARGET_SAMPLE_RATE = 16000;
const MAX_SECONDS = 10; // matches SSL4PR W_config default
const TARGET_NUM_SAMPLES = TARGET_SAMPLE_RATE * MAX_SECONDS;

function setStatus(message, kind = "info") {
  statusEl.textContent = message;
  statusEl.style.borderColor =
    kind === "error" ? "rgba(239,68,68,0.6)" : "rgba(232,238,252,0.12)";
  statusEl.style.background =
    kind === "error" ? "rgba(239,68,68,0.08)" : "rgba(232,238,252,0.06)";
}

function decodeFloat32ToInt16PCM(float32Samples) {
  const out = new Int16Array(float32Samples.length);
  for (let i = 0; i < float32Samples.length; i++) {
    let s = Math.max(-1, Math.min(1, float32Samples[i]));
    out[i] = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
  }
  return out;
}

function writeWavBlobFromFloat32(samples, sampleRate) {
  // 16-bit mono PCM WAV
  const numChannels = 1;
  const bitsPerSample = 16;
  const byteRate = sampleRate * numChannels * (bitsPerSample / 8);
  const blockAlign = numChannels * (bitsPerSample / 8);
  const dataSize = samples.length * (bitsPerSample / 8);

  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  function writeString(offset, str) {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  }

  // RIFF header
  writeString(0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeString(8, "WAVE");

  // fmt subchunk
  writeString(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);

  // data subchunk
  writeString(36, "data");
  view.setUint32(40, dataSize, true);

  const pcm = decodeFloat32ToInt16PCM(samples);
  let offset = 44;
  for (let i = 0; i < pcm.length; i++) {
    view.setInt16(offset, pcm[i], true);
    offset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

function resampleLinear(input, inputRate, outputRate) {
  if (inputRate === outputRate) return input;
  const ratio = inputRate / outputRate;
  const newLen = Math.max(1, Math.round(input.length / ratio));
  const output = new Float32Array(newLen);
  for (let i = 0; i < newLen; i++) {
    const t = i * ratio;
    const i0 = Math.floor(t);
    const i1 = Math.min(input.length - 1, i0 + 1);
    const frac = t - i0;
    output[i] = input[i0] * (1 - frac) + input[i1] * frac;
  }
  return output;
}

function fixToTargetLength(samples) {
  if (samples.length === TARGET_NUM_SAMPLES) return samples;
  if (samples.length > TARGET_NUM_SAMPLES) return samples.slice(0, TARGET_NUM_SAMPLES);

  // Repeat shorter audio (matches SSL4PR dataset behavior).
  const out = new Float32Array(TARGET_NUM_SAMPLES);
  let offset = 0;
  while (offset < TARGET_NUM_SAMPLES) {
    const remaining = TARGET_NUM_SAMPLES - offset;
    const chunk = Math.min(remaining, samples.length);
    out.set(samples.slice(0, chunk), offset);
    offset += chunk;
  }
  return out;
}

function generateSyntheticWav(type) {
  // Synthetic demo clips: used only to test the pipeline/UI.
  const sr = TARGET_SAMPLE_RATE;
  const seconds = MAX_SECONDS;
  const n = sr * seconds;

  const out = new Float32Array(n);
  const rng = (seed) => {
    // Simple deterministic RNG for stable demo generation.
    let x = Math.sin(seed) * 10000;
    return () => {
      x = Math.sin(x) * 10000;
      return x - Math.floor(x);
    };
  };
  const rand = rng(type === "pd" ? 2.0 : 1.0);

  // Envelope (fade in/out) so clipping is less likely.
  function env(i) {
    const t = i / n;
    const fade = 0.08;
    if (t < fade) return t / fade;
    if (t > 1 - fade) return (1 - t) / fade;
    return 1.0;
  }

  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const e = env(i);

    if (type === "hc") {
      const baseFreq = 180;
      const trem = 0.02 * Math.sin(2 * Math.PI * 2.0 * t); // mild amplitude modulation
      const sine = Math.sin(2 * Math.PI * baseFreq * t);
      const noise = (rand() - 0.5) * 0.02; // low noise
      out[i] = e * (0.7 * (1 + trem) * sine + noise);
    } else {
      // More tremor/noise and slightly frequency-varying mixture.
      const tremPhase = Math.sin(2 * Math.PI * 4.0 * t);
      const f1 = 110 + 8 * tremPhase;
      const f2 = 180 - 10 * tremPhase;
      const tremAmp = 0.12 * Math.sin(2 * Math.PI * 5.0 * t);
      const s1 = Math.sin(2 * Math.PI * f1 * t);
      const s2 = Math.sin(2 * Math.PI * f2 * t);
      const noise = (rand() - 0.5) * 0.08; // higher noise
      out[i] = e * ((0.6 * s1 + 0.5 * s2) * (1 + tremAmp) + noise);
    }
  }

  // Normalize
  let maxAbs = 0;
  for (let i = 0; i < out.length; i++) maxAbs = Math.max(maxAbs, Math.abs(out[i]));
  if (maxAbs > 0) {
    for (let i = 0; i < out.length; i++) out[i] /= maxAbs;
  }

  return writeWavBlobFromFloat32(out, sr);
}

async function predictFileOrBlob(blob, filename) {
  const formData = new FormData();
  formData.append("file", blob, filename);

  setStatus("Predicting... (this may take a while on first run)", "info");

  const resp = await fetch("/api/predict", {
    method: "POST",
    body: formData,
  });

  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    setStatus(data.error ? `Error: ${data.error}` : `Prediction failed (${resp.status})`, "error");
    return null;
  }

  const prob = data.parkinsons_prob;
  const pred = data.prediction;
  return { prob, pred };
}

btnUploadPredict.addEventListener("click", async () => {
  const file = fileInput.files && fileInput.files[0];
  if (!file) {
    setStatus("Please choose an audio file first.", "error");
    return;
  }
  const res = await predictFileOrBlob(file, file.name);
  if (!res) return;

  const label = res.pred;
  setStatus(`Result: ${label} (PD probability: ${res.prob.toFixed(3)})`);
});

btnSampleHC.addEventListener("click", async () => {
  const blob = generateSyntheticWav("hc");
  const res = await predictFileOrBlob(blob, "hc_demo.wav");
  if (!res) return;
  setStatus(`HC demo used. Model says: ${res.pred} (PD probability: ${res.prob.toFixed(3)})`);
});

btnSamplePD.addEventListener("click", async () => {
  const blob = generateSyntheticWav("pd");
  const res = await predictFileOrBlob(blob, "pd_demo.wav");
  if (!res) return;
  setStatus(`PD demo used. Model says: ${res.pred} (PD probability: ${res.prob.toFixed(3)})`);
});

btnRecordStart.addEventListener("click", async () => {
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });

    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    const source = audioContext.createMediaStreamSource(mediaStream);

    scriptNode = audioContext.createScriptProcessor(4096, 1, 1);
    recordedChunks = [];
    recordStartTs = Date.now();

    scriptNode.onaudioprocess = (e) => {
      const input = e.inputBuffer.getChannelData(0);
      // Copy chunk to avoid reusing underlying buffer.
      recordedChunks.push(new Float32Array(input));

      // Mute output to avoid echo.
      const out = e.outputBuffer.getChannelData(0);
      out.fill(0);
    };

    // Route: source -> scriptNode -> destination (muted).
    source.connect(scriptNode);
    scriptNode.connect(audioContext.destination);

    btnRecordStart.disabled = true;
    btnRecordStop.disabled = false;
    setStatus("Recording... speak for up to 10 seconds, then click Stop.", "info");
  } catch (err) {
    setStatus(`Microphone error: ${err.message || String(err)}`, "error");
  }
});

btnRecordStop.addEventListener("click", async () => {
  try {
    btnRecordStart.disabled = false;
    btnRecordStop.disabled = true;

    if (scriptNode) scriptNode.disconnect();
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
    }

    let recorded = new Float32Array(0);
    if (recordedChunks.length) {
      let total = 0;
      for (const c of recordedChunks) total += c.length;
      recorded = new Float32Array(total);
      let offset = 0;
      for (const c of recordedChunks) {
        recorded.set(c, offset);
        offset += c.length;
      }
    }

    if (audioContext) {
      const inRate = audioContext.sampleRate;
      // Note: audio can be longer than 10s; the model expects a fixed window.
      let audio16k = resampleLinear(recorded, inRate, TARGET_SAMPLE_RATE);
      audio16k = fixToTargetLength(audio16k);

      const wavBlob = writeWavBlobFromFloat32(audio16k, TARGET_SAMPLE_RATE);

      const res = await predictFileOrBlob(wavBlob, "recorded.wav");
      if (!res) return;

      setStatus(`Recorded audio result: ${res.pred} (PD probability: ${res.prob.toFixed(3)})`);
    }
  } catch (err) {
    setStatus(`Record/Decode error: ${err.message || String(err)}`, "error");
  } finally {
    if (audioContext) await audioContext.close().catch(() => {});
    audioContext = null;
    scriptNode = null;
    mediaStream = null;
    recordedChunks = [];
  }
});

setStatus("Model will load on server startup. First prediction may take time.", "info");

