// CLIP text embeddings of the mood prompts, from the same ONNX CLIP the browser uses (photo search bridge).
//   cd tools && npm i @huggingface/transformers@3.8.1 && node clip_prompts.mjs ../web/data/tracks.json ../web/data/prompts_clip.bin
import { AutoTokenizer, CLIPTextModelWithProjection } from '@huggingface/transformers';
import fs from 'fs';
const id='Xenova/clip-vit-base-patch32';
const prompts=JSON.parse(fs.readFileSync(process.argv[2],'utf8')).prompts;
const tok=await AutoTokenizer.from_pretrained(id), m=await CLIPTextModelWithProjection.from_pretrained(id,{dtype:'fp32'});
const rows=[];
for (const p of prompts){ const o=await m(tok([p],{truncation:true})); const r=Array.from(o.text_embeds.data); const n=Math.hypot(...r); rows.push(...r.map(x=>x/n)); }
fs.writeFileSync(process.argv[3], Buffer.from(new Float32Array(rows).buffer));
console.log('clip prompts', prompts.length, rows.length/prompts.length);
