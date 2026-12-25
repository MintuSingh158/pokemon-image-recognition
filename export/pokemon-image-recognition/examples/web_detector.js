/**
 * Client-side browser SDK for mintucode/pokemon-image-recognition using onnxruntime-web.
 * Runs 100% in the browser — zero backend server needed!
 *
 * Install in React / Next.js / Vite:
 *   npm install onnxruntime-web
 *
 * Usage:
 *   import { loadPokemonDetector } from "./web_detector.js";
 *
 *   const detector = await loadPokemonDetector();
 *   const result = await detector.identify(imgElementOrFile, 5);
 *   if (result.recognized) {
 *     console.log(result.match.display_name, result.match.confidence_percent);
 *   } else {
 *     console.log(result.message); // "Not recognized as a Pokémon"
 *   }
 */

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort.min.mjs";

const DEFAULT_BASE_URL =
  "https://huggingface.co/mintucode/pokemon-image-recognition/resolve/main";
const NOT_RECOGNIZED_MESSAGE = "Not recognized as a Pokémon";

async function imageToInputTensor(imageSource, size = 224) {
  const bitmap =
    imageSource instanceof HTMLImageElement
      ? imageSource
      : await createImageBitmap(imageSource);

  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");

  // Composite transparent images onto neutral #F5F5F5 matching training preprocessing
  ctx.fillStyle = "#F5F5F5";
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(bitmap, 0, 0, size, size);

  const { data } = ctx.getImageData(0, 0, size, size); // RGBA Uint8
  const planeSize = size * size;
  const floatData = new Float32Array(3 * planeSize);

  for (let i = 0; i < planeSize; i++) {
    floatData[i] = (data[i * 4] / 255 - 0.5) / 0.5;                 // R
    floatData[planeSize + i] = (data[i * 4 + 1] / 255 - 0.5) / 0.5; // G
    floatData[2 * planeSize + i] = (data[i * 4 + 2] / 255 - 0.5) / 0.5; // B
  }

  return new ort.Tensor("float32", floatData, [1, 3, size, size]);
}

export async function loadPokemonDetector(baseUrl = DEFAULT_BASE_URL) {
  const cleanBase = baseUrl.replace(/\/+$/, "");
  const [config, labels, session] = await Promise.all([
    fetch(`${cleanBase}/config.json`).then((r) => r.json()),
    fetch(`${cleanBase}/labels.json`).then((r) => r.json()),
    ort.InferenceSession.create(`${cleanBase}/pokemon_detector.onnx`, {
      executionProviders: ["wasm"],
    }),
  ]);

  const inputName = session.inputNames[0];
  const minIsPokemonProb = config?.rejection_thresholds?.min_is_pokemon_prob ?? 0.5;
  const minLogit = config?.rejection_thresholds?.min_logit ?? 62.0;
  const minConfidence = config?.rejection_thresholds?.min_confidence_percent ?? 50.0;
  const highConfidenceLogit = config?.rejection_thresholds?.high_confidence_logit ?? 72.0;

  async function identify(imageSource, topK = 5, options = {}) {
    const isPokeGate = options.minIsPokemonProb ?? minIsPokemonProb;
    const logitGate = options.minLogit ?? minLogit;
    const confGate = options.minConfidence ?? minConfidence;
    const highLogitGate = options.highConfidenceLogit ?? highConfidenceLogit;

    const tensor = await imageToInputTensor(imageSource, config.image_size || 224);
    const outputs = await session.run({ [inputName]: tensor });
    const probs = outputs.probs.data;
    const logits = outputs.logits.data;
    const isPokemonTensor = outputs.is_pokemon_prob ? outputs.is_pokemon_prob.data : null;
    const isPokemonProb = isPokemonTensor ? Number(isPokemonTensor[0]) : null;

    const indices = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]);
    const topIdx = indices[0];
    const topLogit = Number(logits[topIdx]);
    const topConf = Number((probs[topIdx] * 100).toFixed(2));

    const isPokemon =
      isPokemonProb !== null
        ? isPokemonProb >= isPokeGate
        : topLogit >= highLogitGate || (topLogit >= logitGate && topConf >= confGate);

    if (!isPokemon) {
      return {
        recognized: false,
        message: NOT_RECOGNIZED_MESSAGE,
        is_pokemon_prob: isPokemonProb !== null ? Number((isPokemonProb * 100).toFixed(2)) : null,
        match: null,
        predictions: [],
      };
    }

    const topSpeciesId = labels[topIdx].species_id;
    let speciesProbSum = 0;
    for (let i = 0; i < probs.length; i++) {
      if (labels[i].species_id === topSpeciesId) speciesProbSum += probs[i];
    }
    const speciesConfidence = Number((speciesProbSum * 100).toFixed(2));

    const predictions = indices.slice(0, topK).map((idx, i) => ({
      ...labels[idx],
      rank: i + 1,
      confidence_percent: Number((probs[idx] * 100).toFixed(2)),
      probability: Number(probs[idx].toFixed(6)),
      logit: Number(logits[idx].toFixed(4)),
      ...(i === 0 ? { species_confidence_percent: speciesConfidence } : {}),
    }));

    return {
      recognized: true,
      message: `Recognized as ${predictions[0].display_name}`,
      is_pokemon_prob: isPokemonProb !== null ? Number((isPokemonProb * 100).toFixed(2)) : null,
      match: predictions[0],
      predictions,
    };
  }

  return {
    config,
    labels,
    identify,
    async predict(imageSource, topK = 5, options = {}) {
      const res = await identify(imageSource, topK, options);
      return res.predictions;
    },
  };
}
