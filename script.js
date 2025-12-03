/* script.js
   Лінійна модель (softmax) для MNIST у браузері (без Node.js).
   Очікується: (опціонально) mnist_train.csv і mnist_test.csv в тій же папці:
   формát рядка: label,pixel0,pixel1,...,pixel783  (pixels 0..255)
*/

// --------------------------- UI / CANVAS -----------------------------

const canvas = document.getElementById('draw');
const ctx = canvas.getContext('2d');

ctx.fillStyle = 'black';
ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.strokeStyle = 'white';
ctx.lineWidth = 18;
ctx.lineCap = 'round';

let drawing = false;
canvas.addEventListener('pointerdown', e => { drawing = true; ctx.beginPath(); ctx.moveTo(e.offsetX, e.offsetY); });
canvas.addEventListener('pointermove', e => { if(!drawing) return; ctx.lineTo(e.offsetX, e.offsetY); ctx.stroke(); });
canvas.addEventListener('pointerup', () => drawing = false);
canvas.addEventListener('pointerleave', () => drawing = false);

document.getElementById('clearBtn').addEventListener('click', clearCanvas);
document.getElementById('trainBtn').addEventListener('click', () => trainModel());
document.getElementById('predictBtn').addEventListener('click', doPredict);
document.getElementById('saveBtn').addEventListener('click', saveWeightsToLocal);
document.getElementById('loadBtn').addEventListener('click', loadWeightsFromLocal);

function clearCanvas(){
  ctx.fillStyle = 'black';
  ctx.fillRect(0,0,canvas.width, canvas.height);
  document.getElementById('result').textContent = '—';
  document.getElementById('probabilities').textContent = '';
}

// downscale 280->28 and return Float32Array(784) with values 0..1 (1 = ink)
function downscaleTo28(){
  const tmp = document.createElement('canvas');
  tmp.width = 28; tmp.height = 28;
  const tctx = tmp.getContext('2d');
  tctx.drawImage(canvas, 0,0,28,28);
  const img = tctx.getImageData(0,0,28,28).data;
  const out = new Float32Array(28*28);
  for (let i=0;i<28*28;i++){
    const r = img[i*4], g = img[i*4+1], b = img[i*4+2];
    // canvas background is black, strokes white -> normalize so 1 means ink
    out[i] = (r + g + b) / 3 / 255;
  }
  // show thumbnail
  const thumb = document.getElementById('thumb').getContext('2d');
  thumb.imageSmoothingEnabled = false;
  thumb.drawImage(canvas, 0,0,28,28);
  return out;
}

// --------------------------- MODEL (linear) --------------------------

const INPUT_SIZE = 28 * 28;
const OUTPUT_SIZE = 10;

// weights: W[output][input], biases b[output]
let W = new Array(OUTPUT_SIZE).fill(0).map(()=> new Float32Array(INPUT_SIZE));
let b = new Float32Array(OUTPUT_SIZE);

function initRandomly(scale = 0.01){
  for (let i=0;i<OUTPUT_SIZE;i++){
    for (let j=0;j<INPUT_SIZE;j++) W[i][j] = (Math.random()*2 - 1) * scale;
    b[i] = 0;
  }
}
initRandomly();

// numerically stable softmax on array of numbers -> returns Array
function softmax(logits){
  const maxL = Math.max(...logits);
  const exps = new Array(logits.length);
  let sum = 0;
  for (let i=0;i<logits.length;i++){
    const e = Math.exp(logits[i] - maxL);
    exps[i] = e;
    sum += e;
  }
  for (let i=0;i<exps.length;i++) exps[i] /= sum;
  return exps;
}

// predict probabilities for single input Float32Array length 784
function predictProbs(x){
  const logits = new Array(OUTPUT_SIZE);
  for (let k=0;k<OUTPUT_SIZE;k++){
    let s = b[k];
    const Wk = W[k];
    // dot product
    let acc = 0;
    for (let j=0;j<INPUT_SIZE;j++) acc += Wk[j] * x[j];
    logits[k] = s + acc;
  }
  return softmax(logits);
}

// --------------------------- DATA LOADING -----------------------------

// try to fetch CSV files from project folder: mnist_train.csv and mnist_test.csv
// CSV format: label,p0,p1,...,p783  (p values 0..255)
async function loadCSV(path, limit = null){
  try {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const txt = await res.text();
    const lines = txt.trim().split(/\r?\n/);
    const data = [];
    for (let i = 0; i < lines.length; i++){
      const line = lines[i].trim();
      if (!line) continue;
      const parts = line.split(',');
      if (parts.length < INPUT_SIZE + 1) continue;
      const label = parseInt(parts[0], 10);
      const arr = new Float32Array(INPUT_SIZE);
      for (let j=0;j<INPUT_SIZE;j++){
        arr[j] = parseFloat(parts[j+1]) / 255.0;
      }
      data.push({ input: arr, label });
      if (limit && data.length >= limit) break;
    }
    return data;
  } catch (err) {
    // rethrow to be handled by caller
    throw err;
  }
}

// If no CSV present, we provide a tiny synthetic dataset (ONLY FOR DEMO).
function buildDemoDataset(){
  // WARNING: це НЕ реальний MNIST — тільки щоб перевірити pipeline
  const train = [];
  const test = [];
  for (let d=0; d<10; d++){
    const v = new Float32Array(INPUT_SIZE);
    v[Math.floor(INPUT_SIZE/2) + d] = 1; // tiny signal
    train.push({ input: v, label: d });
    test.push({ input: v, label: d });
  }
  return { train, test };
}

// global dataset variables
let trainSet = [];
let testSet = [];

// attempt to load CSV files; if fail, fallback to demo small dataset
async function prepareData(){
  setStatus('Спроба завантажити mnist_train.csv / mnist_test.csv з папки проєкту...');
  try {
    const trains = await loadCSV('mnist_train.csv'); // no limit by default
    const tests = await loadCSV('mnist_test.csv');
    if (trains.length === 0 || tests.length === 0) throw new Error('порожні файли');
    trainSet = trains;
    testSet = tests;
    setStatus(`Завантажено CSV: train=${trainSet.length}, test=${testSet.length}`);
    return;
  } catch (err) {
    console.warn('CSV load failed:', err);
    setStatus('CSV не знайдено або помилка. Використовується малий демонстраційний набір.');
    const small = buildDemoDataset();
    trainSet = small.train;
    testSet = small.test;
  }
}

// --------------------------- TRAINING LOOP ---------------------------

function crossEntropyLoss(probs, label){
  return -Math.log(probs[label] + 1e-12);
}

// Train using mini-batch SGD
async function trainModel(options = {}) {
  const epochs = (options.epochs !== undefined && options.epochs !== null)
    ? options.epochs
    : (parseInt(document.getElementById('epochs').value, 10) || 12);

const batchSize = (options.batchSize !== undefined && options.batchSize !== null)
    ? options.batchSize
    : (parseInt(document.getElementById('batchSize').value, 10) || 64);

const lr = (options.lr !== undefined && options.lr !== null)
    ? options.lr
    : (parseFloat(document.getElementById('lr').value) || 0.1);

  if (!trainSet || trainSet.length === 0) {
    setStatus('Немає тренувальних даних!');
    return;
  }

  initRandomly(0.01); // reinitialize weights for clean training

  for (let epoch=0; epoch<epochs; epoch++){
    // shuffle
    for (let i=trainSet.length-1;i>0;i--){
      const j = Math.floor(Math.random()*(i+1));
      [trainSet[i], trainSet[j]] = [trainSet[j], trainSet[i]];
    }

    let epochLoss = 0;

    for (let start = 0; start < trainSet.length; start += batchSize){
      const end = Math.min(start + batchSize, trainSet.length);
      // accum gradients
      const dW = new Array(OUTPUT_SIZE).fill(0).map(()=> new Float32Array(INPUT_SIZE));
      const db = new Float32Array(OUTPUT_SIZE);

      for (let idx=start; idx<end; idx++){
        const sample = trainSet[idx];
        const x = sample.input;
        const y = sample.label;
        const probs = predictProbs(x); // returns Array length 10
        epochLoss += crossEntropyLoss(probs, y);

        // grad_logits = probs - onehot(y)
        for (let k=0;k<OUTPUT_SIZE;k++){
          const g = probs[k] - (k === y ? 1 : 0);
          db[k] += g;
          const dWk = dW[k];
          for (let j=0;j<INPUT_SIZE;j++) dWk[j] += g * x[j];
        }
      }

      // update params (average over batch)
      const bs = end - start;
      for (let k=0;k<OUTPUT_SIZE;k++){
        b[k] -= (lr / bs) * db[k];
        const Wk = W[k];
        const dWk = dW[k];
        for (let j=0;j<INPUT_SIZE;j++) Wk[j] -= (lr / bs) * dWk[j];
      }
    }

    // evaluate on testSet
    let correct = 0;
    for (let i=0;i<testSet.length;i++){
      const p = predictProbs(testSet[i].input);
      const pred = p.indexOf(Math.max(...p));
      if (pred === testSet[i].label) correct++;
    }
    const acc = (correct / testSet.length * 100).toFixed(2);
    const avgLoss = (epochLoss / trainSet.length).toFixed(4);
    setStatus(`Епоха ${epoch+1}/${epochs} — loss=${avgLoss} — test_acc=${acc}%`);
    // let UI breathe
    await new Promise(r => setTimeout(r, 50));
  }

  setStatus('Навчання завершено — модель готова');
}

// --------------------------- PREDICT UI -------------------------------

function doPredict(){
  const x = downscaleTo28();
  const probs = predictProbs(x);
  const pred = probs.indexOf(Math.max(...probs));
  document.getElementById('result').textContent = pred;
  let s = '';
  for (let i=0;i<probs.length;i++) s += `${i}: ${(probs[i]*100).toFixed(2)}%\n`;
  document.getElementById('probabilities').textContent = s;
  setStatus('Передбачення виконано');
}

// --------------------------- SAVE / LOAD -----------------------------

function saveWeightsToLocal(){
  const model = { W: W.map(r => Array.from(r)), b: Array.from(b) };
  localStorage.setItem('linear_mnist_model', JSON.stringify(model));
  setStatus('Ваги збережено в localStorage');
}

function loadWeightsFromLocal(){
  const raw = localStorage.getItem('linear_mnist_model');
  if (!raw) { setStatus('У localStorage немає збережених ваг'); return; }
  const m = JSON.parse(raw);
  if (!m.W || !m.b) { setStatus('Неправильний формат ваг'); return; }
  for (let i=0;i<OUTPUT_SIZE;i++) W[i] = Float32Array.from(m.W[i]);
  b = Float32Array.from(m.b);
  setStatus('Ваги завантажено з localStorage');
}

// --------------------------- UTIL ------------------------------------

function setStatus(s){ document.getElementById('status').textContent = 'Статус: ' + s; }

// --------------------------- BOOT ------------------------------------

(async function main(){
  setStatus('Підготовка даних...');
  await prepareData(); // зпрабує завантажити CSV, інакше вбудований demo
  setStatus('Готово — натисніть "Навчити" (якщо хочете натренувати) або "Завантажити ваги".');
})();
