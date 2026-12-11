// Generates Figure-1-gauge-orbit.svg (and a preview HTML) from the physics constants.
// Run: node generate_figure.mjs   (Node 16+, no dependencies)
import { writeFileSync } from 'node:fs';

// ---- physics: quantum Rabi model, g = 0.8 ω_c, Δ = 0.7 ω_c (exact diagonalization) ----
// Reference gauge λ = 0 is the corrected Coulomb gauge; λ = -αη with η = g/ω_c, G = σx, Q = 1.
const ETA = 0.8, N0 = 0.1362, C = 0.6626, Q = 1;
const nf = a => N0 - C * ETA * a + Q * ETA * ETA * a * a;   // <a†a>_α
const LSTAR = C / (2 * ETA * Q);                 // α_min = 0.414
const FLOOR = N0 - C * C / (4 * Q);              // <a†a>_min = 0.0265
const L0 = -0.15, L1 = 1.15;                     // plotted α range (Coulomb 0, dipole 1)
const X2 = 0.7423;                               // <x²>, gauge invariant (squeezed)
const pSemi = a => Math.sqrt(4 * nf(a) + 2 - X2); // sqrt(<p²>), from <a†a> = (<x²>+<p²>-2)/4
const SAMPLES = [0, 0.2, LSTAR, 0.7, 1];         // Coulomb, ..., α_min, ..., dipole

// ---- page geometry (1 SVG unit = 1 pt; include at scale 1 in LaTeX) ----
const W = 452, H = 306;
const PX0 = 46, PX1 = 444, PYB = 262, PYT = 100, NMAX = 0.4;
const CY = 54, S = 16;                           // ellipse row centre, pt per quadrature unit

const X = l => PX0 + (l - L0) / (L1 - L0) * (PX1 - PX0);
const Y = v => PYB - v / NMAX * (PYB - PYT);
const f = v => v.toFixed(1);
const fy = Y(FLOOR), sx = X(LSTAR), sRy = pSemi(LSTAR) * S, rx = Math.sqrt(X2) * S;
const SERIF = 'STIX Two Text, Times New Roman, Times, serif';
const it = t => `<tspan font-style="italic">${t}</tspan>`;
const adag = `⟨${it('a')}<tspan>†</tspan>${it('a')}⟩`;
const amin = `${it('α')}<tspan font-size="7.5" dy="2">min</tspan><tspan dy="-2"></tspan>`;

const pts = [];
for (let i = 0; i <= 120; i++) { const l = L0 + (L1 - L0) * i / 120; pts.push(f(X(l)) + ',' + f(Y(nf(l)))); }
const curve = 'M' + pts.join(' L');
const wedge = curve + ` L${f(PX1)},${f(fy)} L${f(PX0)},${f(fy)} Z`;

let row = '', marks = '';
for (const l of SAMPLES) {
  const n = nf(l), ry = pSemi(l) * S, cx = X(l), my = Y(n), st = Math.abs(l - LSTAR) < 1e-9;
  row += `<circle cx="${f(cx)}" cy="${CY}" r="${S}" fill="none" stroke="#888888" stroke-width="0.7" stroke-dasharray="2.5 2"/>`;
  row += `<ellipse cx="${f(cx)}" cy="${CY}" rx="${f(rx)}" ry="${f(ry)}" fill="#0072B2" fill-opacity="${st ? 0.22 : 0.07}" stroke="${st ? '#0072B2' : '#6a9cc4'}" stroke-width="${st ? 1.5 : 0.9}"/>`;
  row += `<line x1="${f(cx)}" y1="${f(CY + ry + 3)}" x2="${f(cx)}" y2="${f(my - (st ? 7 : 6))}" stroke="#bbbbbb" stroke-width="0.6" stroke-dasharray="1.5 2"/>`;
  marks += `<circle cx="${f(cx)}" cy="${f(my)}" r="${st ? 4.2 : 2.9}" fill="${st ? '#E69F00' : '#0072B2'}" stroke="#222222" stroke-width="${st ? 1.1 : 0.6}"/>`;
}
const vx = X(SAMPLES[0]), X0 = X(0), X1 = X(1);

const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}pt" height="${H}pt" viewBox="0 0 ${W} ${H}" font-family="${SERIF}">
<defs><marker id="ah" markerWidth="6" markerHeight="6" refX="4.5" refY="2.5" orient="auto"><path d="M0,0 L5,2.5 L0,5 Z" fill="#777777"/></marker></defs>
<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>
${row}
<text x="4" y="13" font-size="9.5" fill="#777777" font-style="italic">vacuum (${it('n')} = 0)</text>
<line x1="40" y1="16" x2="${f(vx - S * 0.75)}" y2="${f(CY - S * 0.66)}" stroke="#999999" stroke-width="0.6"/>
<text x="${f(sx - 70)}" y="13" text-anchor="middle" font-size="10" fill="#333333">${it('x')} = ${it('a')} + ${it('a')}† : fixed</text>
<line x1="${f(sx - 44)}" y1="16" x2="${f(sx - rx - 2)}" y2="${CY}" stroke="#777777" stroke-width="0.6" marker-end="url(#ah)"/>
<text x="${f(sx + 17)}" y="13" font-size="10" fill="#333333">${it('p')} → ${it('p')} + 2${it('λG')} : breathes</text>
<line x1="${f(sx + 17)}" y1="16" x2="${f(sx + 3)}" y2="${f(CY - sRy - 1)}" stroke="#777777" stroke-width="0.6" marker-end="url(#ah)"/>
<rect x="${PX0}" y="${f(fy)}" width="${PX1 - PX0}" height="${f(PYB - fy)}" fill="#0072B2" fill-opacity="0.16"/>
<path d="${wedge}" fill="#968c7d" fill-opacity="0.15"/>
<line x1="${PX0}" y1="${PYT - 6}" x2="${PX0}" y2="${PYB}" stroke="#222222" stroke-width="0.9"/>
<line x1="${PX0}" y1="${PYB}" x2="${PX1 + 4}" y2="${PYB}" stroke="#222222" stroke-width="0.9"/>
<line x1="${PX0}" y1="${f(fy)}" x2="${PX1}" y2="${f(fy)}" stroke="#0072B2" stroke-width="1.5"/>
<line x1="${f(sx)}" y1="${f(fy)}" x2="${f(sx)}" y2="${PYB}" stroke="#b07d00" stroke-width="0.6" stroke-dasharray="2.5 2.5"/>
<path d="${curve}" fill="none" stroke="#E69F00" stroke-width="2.2" stroke-linejoin="round"/>
${marks}
<text x="${f(sx + 12)}" y="116" font-size="10.5" fill="#111111">${adag}<tspan font-size="7.5" dy="2" font-style="italic">λ</tspan><tspan dy="-2"> =</tspan></text>
<text x="${f(sx + 12)}" y="130" font-size="10.5" fill="#111111">${it('n')}<tspan font-size="7.5" dy="2">0</tspan><tspan dy="-2"> + ${it('Cλ')} + ${it('Qλ')}²</tspan></text>
<text x="${f(sx + 12)}" y="144" font-size="10.5" fill="#111111">${it('λ')} = −${it('αη')}</text>
<text x="50" y="233" font-size="9.5" fill="#7a6e58" font-style="italic">removable:</text>
<text x="50" y="244" font-size="9.5" fill="#7a6e58" font-style="italic">frame-dependent</text>
<text x="${PX1}" y="235" text-anchor="end" font-size="10.5" fill="#005f96">${adag}<tspan font-size="7.5" dy="2">min</tspan><tspan dy="-2"> = ${it('n')}</tspan><tspan font-size="7.5" dy="2">0</tspan><tspan dy="-2"> − ${it('C')}²/4${it('Q')} &gt; 0</tspan></text>
<text x="${PX1}" y="247" text-anchor="end" font-size="9.5" fill="#2f6d94" font-style="italic">irreducible floor, gauge invariant</text>
<g font-size="10" fill="#222222">
<line x1="${f(X0)}" y1="${PYB}" x2="${f(X0)}" y2="${PYB + 4}" stroke="#222222" stroke-width="0.9"/>
<line x1="${f(sx)}" y1="${PYB}" x2="${f(sx)}" y2="${PYB + 4}" stroke="#222222" stroke-width="0.9"/>
<line x1="${f(X1)}" y1="${PYB}" x2="${f(X1)}" y2="${PYB + 4}" stroke="#222222" stroke-width="0.9"/>
<text x="${f(X0)}" y="${PYB + 14}" text-anchor="middle">0</text>
<text x="${f(X0)}" y="${PYB + 25}" text-anchor="middle" font-size="9">Coulomb</text>
<text x="${f(sx)}" y="${PYB + 14}" text-anchor="middle" fill="#9a6c00">${amin}</text>
<text x="${f(X1)}" y="${PYB + 14}" text-anchor="middle">1</text>
<text x="${f(X1)}" y="${PYB + 25}" text-anchor="middle" font-size="9">dipole</text>
</g>
<text x="${(PX0 + PX1) / 2}" y="${PYB + 39}" text-anchor="middle" font-size="10.5" fill="#222222">gauge parameter ${it('α')} = −${it('λ')}/${it('η')}</text>
<text x="40" y="${PYB + 3.5}" text-anchor="end" font-size="9.5" fill="#666666">0</text>
<text x="0" y="0" font-size="10.5" fill="#222222" text-anchor="middle" transform="translate(28 ${(PYB + PYT) / 2 - 4}) rotate(-90)">photon number ${adag}<tspan font-size="7.5" dy="2" font-style="italic">α</tspan></text>
</svg>`;

writeFileSync('Figure-1-gauge-orbit.svg', svg);
writeFileSync('preview.html', `<!doctype html><html><head><meta charset="utf-8"><link href="https://fonts.googleapis.com/css2?family=STIX+Two+Text:ital@0;1&display=swap" rel="stylesheet"><style>@page{size:${W}pt ${H}pt;margin:0}html,body{margin:0;background:#fff}svg{display:block}</style></head><body>${svg}</body></html>`);
console.log(`wrote Figure-1-gauge-orbit.svg (${W}x${H} pt), floor=${FLOOR}, α_min=${LSTAR}`);
