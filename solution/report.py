from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

try:
    from .charts import CHART_TITLES, CHART_NOTES
except Exception:
    CHART_TITLES: dict = {}
    CHART_NOTES: dict = {}


# ── CSS self-contained ────────────────────────────────────────────────────────
_CSS = """
:root{
  --bg:#0a0e1a;--bg2:#111827;--bg3:#1a2234;--bg4:#1e293b;
  --border:rgba(255,255,255,0.07);--border2:rgba(255,255,255,0.13);
  --text:#e2e8f0;--muted:#64748b;--dim:#94a3b8;
  --green:#10b981;--blue:#3b82f6;--amber:#f59e0b;--red:#ef4444;--purple:#8b5cf6
}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{background:var(--bg);color:var(--text);
  font-family:system-ui,-apple-system,'Segoe UI',Helvetica,sans-serif;
  line-height:1.5;min-height:100vh}

/* ── HEADER ── */
.hdr{background:linear-gradient(135deg,#0c1120 0%,#111827 100%);
  border-bottom:1px solid var(--border2);padding:14px 28px;
  position:sticky;top:0;z-index:100}
.hdr-inner{max-width:1440px;margin:0 auto;display:flex;
  justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
.hdr-title{font-size:19px;font-weight:800;letter-spacing:-.4px;color:#fff;line-height:1.2}
.hdr-title .acc{color:var(--green)}
.hdr-sub{font-size:11px;color:var(--muted);margin-top:2px}
.hdr-pills{display:flex;gap:7px;flex-wrap:wrap;align-items:center}
.pill{background:rgba(255,255,255,0.05);border:1px solid var(--border2);
  border-radius:20px;padding:3px 10px;font-size:11px;color:var(--dim);white-space:nowrap}
.pill-green{border-color:var(--green);color:var(--green)}
.pill-blue{border-color:var(--blue);color:var(--blue)}

/* ── LAYOUT ── */
main{max-width:1440px;margin:0 auto;padding:26px 28px 0}
section{margin-bottom:32px}
.sec-lbl{font-size:10px;font-weight:700;letter-spacing:1.5px;
  text-transform:uppercase;color:var(--muted);margin-bottom:11px;display:flex;
  align-items:center;gap:8px}

/* ── CARDS ── */
.card{background:var(--bg2);border:1px solid var(--border);border-radius:16px;
  padding:20px;position:relative;overflow:hidden;transition:border-color .18s,box-shadow .18s}
.card:hover{border-color:var(--border2);box-shadow:0 4px 20px rgba(0,0,0,.4)}
.c-lbl{font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase;
  color:var(--muted);margin-bottom:8px}
.c-val{font-size:32px;font-weight:800;line-height:1;color:#fff}
.c-unit{font-size:12px;font-weight:400;color:var(--muted);margin-left:3px}
.c-sub{font-size:12px;color:var(--dim);margin-top:5px}
.stripe{position:absolute;top:0;left:0;right:0;height:3px;border-radius:16px 16px 0 0}

/* ── HERO GRID ── */
.hero{display:grid;grid-template-columns:164px 1fr 1fr 1fr;gap:12px;align-items:stretch}
@media(max-width:980px){.hero{grid-template-columns:1fr 1fr}}
@media(max-width:520px){.hero{grid-template-columns:1fr}}
.score-card{display:flex;flex-direction:column;align-items:center;justify-content:center;
  text-align:center;background:var(--bg2);border:1px solid var(--border);
  border-radius:16px;padding:18px 12px;transition:border-color .18s,box-shadow .18s}
.score-card:hover{border-color:var(--border2)}
.score-card .c-lbl{margin-bottom:4px}
.t-bar{height:6px;border-radius:3px;background:var(--bg4);margin:9px 0 7px;overflow:hidden}
.t-fill{height:100%;border-radius:3px;background:linear-gradient(90deg,var(--green),#059669)}
.t-row{display:flex;justify-content:space-between;align-items:baseline;gap:4px}
.t-prod{font-size:22px;font-weight:800;color:var(--green)}
.t-idle{font-size:22px;font-weight:800;color:var(--red)}
.t-lbl{font-size:10px;color:var(--muted);margin-left:2px}
.pred-rows{display:flex;flex-direction:column;gap:6px;margin-top:4px}
.pred-item{display:flex;align-items:baseline;gap:5px}
.pred-val{font-size:28px;font-weight:800;color:#fff;line-height:1}
.pred-unit{font-size:12px;color:var(--muted)}
.pred-note{font-size:10px;color:var(--muted);margin-top:5px;font-style:italic;line-height:1.4}

/* ── OPS GRID ── */
.ops{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:760px){.ops{grid-template-columns:1fr}}
.ls-badge{display:inline-flex;align-items:center;gap:6px;padding:4px 12px;
  border-radius:20px;font-size:13px;font-weight:700;margin-bottom:8px;border:1px solid}
.ls-action{font-size:13px;color:var(--dim);line-height:1.65;background:var(--bg3);
  padding:10px 13px;border-radius:9px;border-left:3px solid;margin-top:8px}
.ls-stats{display:flex;gap:20px;margin-top:12px;flex-wrap:wrap}
.ls-stat-lbl{font-size:10px;text-transform:uppercase;letter-spacing:1px;
  color:var(--muted);display:block;margin-bottom:1px}
.ls-stat-val{font-size:20px;font-weight:700;color:#fff;display:block}
.al-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
.al-badge{border-radius:10px;padding:2px 8px;font-size:11px;font-weight:700}
.al-badge-red{background:var(--red);color:#fff}
.al-badge-green{background:var(--green);color:#fff}
.al-scroll{display:flex;flex-direction:column;gap:6px;max-height:248px;overflow-y:auto;padding-right:3px}
.al-scroll::-webkit-scrollbar{width:3px}
.al-scroll::-webkit-scrollbar-thumb{background:rgba(255,255,255,.14);border-radius:2px}
.al-item{background:var(--bg3);border-radius:8px;padding:8px 12px;border-left:3px solid;
  display:flex;flex-direction:column;gap:2px}
.al-row{display:flex;justify-content:space-between;align-items:center}
.al-type{font-size:12px;font-weight:700}
.al-time{font-size:11px;color:var(--muted);font-family:'Courier New',monospace}
.al-msg{font-size:12px;color:var(--dim);line-height:1.4}
.al-high{border-left-color:var(--red)}.al-high .al-type{color:var(--red)}
.al-med{border-left-color:var(--amber)}.al-med .al-type{color:var(--amber)}
.no-alerts{text-align:center;padding:28px 14px;color:var(--muted);font-size:13px}

/* ── LIVE VIDEO ── */
.live-grid{display:grid;grid-template-columns:1fr 290px;gap:14px;align-items:start}
@media(max-width:820px){.live-grid{grid-template-columns:1fr}}
.vid-outer{position:relative;border-radius:14px;overflow:hidden;background:#000;
  border:1px solid var(--border2)}
video{width:100%;display:block;max-height:440px;object-fit:contain;background:#000}
.vid-bar{display:flex;gap:7px;padding:9px 12px;background:var(--bg3);flex-wrap:wrap;align-items:center}
.vid-btn{background:var(--bg4);border:1px solid var(--border2);border-radius:7px;
  color:var(--dim);font-size:12px;padding:4px 10px;cursor:pointer;transition:all .15s;
  font-family:inherit}
.vid-btn:hover,.vid-btn.active{background:var(--blue);border-color:var(--blue);color:#fff}
.vid-hint{padding:6px 12px;font-size:10px;color:var(--muted);background:var(--bg3);
  border-top:1px solid var(--border);display:flex;gap:8px;flex-wrap:wrap}
kbd{background:var(--bg4);border:1px solid var(--border2);border-radius:3px;
  padding:1px 5px;font-family:'Courier New',monospace;font-size:10px;color:var(--dim)}
#live-badge{background:var(--red);color:#fff;font-size:10px;font-weight:700;
  letter-spacing:1px;padding:3px 8px;border-radius:8px;display:none;
  animation:livepulse 1.4s ease-in-out infinite}
@keyframes livepulse{0%,100%{opacity:1}50%{opacity:.45}}
.lc{background:var(--bg2);border:1px solid var(--border);border-radius:12px;padding:14px}
.lc+.lc{margin-top:10px}
.lc-title{font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase;
  color:var(--muted);margin-bottom:10px}
.lv-row{display:flex;justify-content:space-between;align-items:baseline;
  padding:5px 0;border-bottom:1px solid var(--border)}
.lv-row:last-child{border-bottom:none}
.lv-lbl{font-size:12px;color:var(--muted)}
.lv-val{font-size:13px;font-weight:700;color:var(--text);font-family:'Courier New',monospace}
#lv-status{font-size:16px;font-weight:800;margin-bottom:10px;color:var(--dim)}
.tl-outer{background:var(--bg2);border:1px solid var(--border);border-radius:14px;
  padding:14px;margin-top:12px}
.tl-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
#tl-canvas{display:block;width:100%;cursor:crosshair;border-radius:6px}
.tl-legend{display:flex;gap:14px;margin-top:8px;flex-wrap:wrap}
.tl-leg{display:flex;align-items:center;gap:5px;font-size:11px;color:var(--muted)}
.tl-dot{width:10px;height:10px;border-radius:2px;flex-shrink:0}

/* ── CHARTS ── */
.cg{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.cg .cwide{grid-column:1/-1}
@media(max-width:740px){.cg{grid-template-columns:1fr}}
.cc{background:var(--bg2);border:1px solid var(--border);border-radius:14px;
  padding:16px;overflow:hidden;transition:border-color .18s}
.cc:hover{border-color:var(--border2)}
.cc h3{font-size:12px;font-weight:600;color:var(--dim);margin-bottom:10px}
.cc img{width:100%;border-radius:7px;display:block}
.cc-note{margin-top:8px;font-size:11px;color:var(--muted);line-height:1.5;
  background:var(--bg3);padding:7px 10px;border-radius:6px;border-left:2px solid var(--blue)}
.no-charts{text-align:center;padding:36px;color:var(--muted);
  background:var(--bg2);border:1px solid var(--border);border-radius:14px;grid-column:1/-1}

/* ── JURY ── */
.jg{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:740px){.jg{grid-template-columns:1fr}}
.jc{background:var(--bg2);border:1px solid var(--border);border-radius:14px;padding:18px;
  transition:border-color .18s}
.jc:hover{border-color:var(--border2)}
.jq{font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.9px;
  color:var(--green);margin-bottom:8px;padding-bottom:7px;border-bottom:1px solid var(--border)}
.ja{font-size:13px;color:var(--dim);line-height:1.7}
.ja strong{color:var(--text);font-weight:600}

/* ── TABLE ── */
.tbl-wrap{overflow-x:auto;border-radius:12px;border:1px solid var(--border)}
.tbl-wrap table{width:100%;border-collapse:collapse;font-size:12px}
.tbl-wrap thead tr{background:var(--bg3)}
.tbl-wrap th{padding:9px 12px;text-align:left;font-size:10px;font-weight:700;
  text-transform:uppercase;letter-spacing:.8px;color:var(--muted);
  white-space:nowrap;border-bottom:1px solid var(--border2)}
.tbl-wrap td{padding:7px 12px;border-bottom:1px solid var(--border);color:var(--dim)}
.tbl-wrap tr:last-child td{border-bottom:none}
.cycle-row{cursor:pointer;transition:background .1s}
.cycle-row:hover td{background:var(--bg4)!important}
.cycle-row.row-active td{background:rgba(59,130,246,.13)!important;
  box-shadow:inset 2px 0 0 var(--blue)}
.tag{display:inline-block;padding:1px 7px;border-radius:8px;font-size:11px;font-weight:600}
.tag-t{background:rgba(16,185,129,.13);color:#10b981}
.tag-f{background:rgba(239,68,68,.1);color:#ef4444}
.tag-n{background:rgba(100,116,139,.1);color:#64748b}
.n-mono{font-family:'Courier New',monospace}

/* ── TECH FOOTER ── */
.tk-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));
  gap:9px;margin-top:12px}
.tk-item{background:var(--bg2);border:1px solid var(--border);border-radius:9px;padding:10px 13px}
.tk-lbl{font-size:10px;text-transform:uppercase;letter-spacing:1px;color:var(--muted);margin-bottom:2px}
.tk-val{font-size:13px;font-weight:700;color:var(--text);
  font-family:'Courier New',monospace;word-break:break-all}
.recs{list-style:none;display:flex;flex-direction:column;gap:6px;margin-top:10px}
.recs li{background:var(--bg3);padding:8px 12px;border-radius:7px;
  font-size:13px;color:var(--dim);border-left:2px solid var(--blue);line-height:1.5}
.foot{text-align:center;padding:18px 28px;color:var(--muted);font-size:11px;
  border-top:1px solid var(--border);margin-top:36px}
"""


# ── JavaScript interactive timeline ──────────────────────────────────────────
_JS_TEMPLATE = r"""
(function(){
'use strict';
// polyfill roundRect
if(!CanvasRenderingContext2D.prototype.roundRect){
  CanvasRenderingContext2D.prototype.roundRect=function(x,y,w,h,r){
    r=Math.min(r,w/2,h/2);
    this.beginPath();this.moveTo(x+r,y);
    this.arcTo(x+w,y,x+w,y+h,r);this.arcTo(x+w,y+h,x,y+h,r);
    this.arcTo(x,y+h,x,y,r);this.arcTo(x,y,x+w,y,r);
    this.closePath();
  };
}

var CYCLES=__CYCLES__;
var T_END=__T_END__;
var V_OFF=__V_OFF__;
var SRC_R='__SRC_R__';
var SRC_L='__SRC_L__';
var CAM_MODE='__CAM_MODE__';

var video=document.getElementById('mpv');
var canvas=document.getElementById('tl-canvas');
var badge=document.getElementById('live-badge');
if(!video||!canvas)return;
var ctx=canvas.getContext('2d');
var imuNow=0;
var usingRight=CAM_MODE!=='left';

var C={vp:'#10b981',vf:'#f59e0b',inv:'#ef4444',dead:'#374151',
       scrub:'#60a5fa',bg:'#111827',row:'#1a2234',txt:'#64748b'};

function imuToVid(t){return Math.max(0,t+V_OFF);}
function vidToImu(t){return t-V_OFF;}
function fmt(s){var m=Math.floor(s/60),sec=Math.floor(s%60);return m+':'+(sec<10?'0':'')+sec;}

function resize(){
  var dpr=window.devicePixelRatio||1;
  var w=canvas.parentElement.clientWidth;
  canvas.width=Math.round(w*dpr);
  canvas.height=Math.round(88*dpr);
  canvas.style.width=w+'px';
  canvas.style.height='88px';
  ctx.scale(dpr,dpr);
  draw();
}

function draw(){
  var W=parseInt(canvas.style.width)||canvas.width;
  var H=88,PAD=36,IW=W-PAD*2;
  ctx.clearRect(0,0,W,H);
  ctx.fillStyle=C.bg;ctx.fillRect(0,0,W,H);

  function tx(t){return PAD+(t/T_END)*IW;}

  // Row labels
  ctx.fillStyle=C.txt;ctx.font='9px system-ui';ctx.textAlign='right';
  ctx.fillText('Ciclos',PAD-4,22+11);
  ctx.fillText('Prog.',PAD-4,44+7);

  // Background rows
  ctx.fillStyle='#1a2234';ctx.fillRect(PAD,14,IW,22);
  ctx.fillStyle=C.dead;ctx.fillRect(PAD,40,IW,10);

  // Cycle blocks
  for(var i=0;i<CYCLES.length;i++){
    var c=CYCLES[i];
    var x0=tx(c.s0),x1=tx(c.s1),w=Math.max(2,x1-x0);
    var active=imuNow>=c.s0&&imuNow<=c.s1;
    ctx.fillStyle=c.vp?C.vp:c.vf?C.vf:C.inv;
    ctx.globalAlpha=active?1:.72;
    if(active){ctx.shadowBlur=8;ctx.shadowColor=C.scrub;}
    ctx.fillRect(x0,14,w,22);
    ctx.shadowBlur=0;ctx.globalAlpha=1;
    // progress row
    if(c.s1<=imuNow){
      ctx.fillStyle=c.vp?C.vp:c.vf?C.vf:C.inv;
      ctx.fillRect(x0,40,w,10);
    } else if(c.s0<imuNow){
      ctx.fillStyle=c.vp?C.vp:c.vf?C.vf:C.inv;
      ctx.fillRect(x0,40,tx(imuNow)-x0,10);
    }
  }

  // Scrubber
  var sx=tx(imuNow);
  ctx.strokeStyle=C.scrub;ctx.lineWidth=2;
  ctx.setLineDash([3,2]);
  ctx.beginPath();ctx.moveTo(sx,6);ctx.lineTo(sx,H-14);ctx.stroke();
  ctx.setLineDash([]);
  // time bubble
  ctx.fillStyle=C.scrub;ctx.textAlign=sx>W/2?'right':'left';
  ctx.font='bold 9px system-ui';
  ctx.fillText(fmt(imuNow),sx+(sx>W/2?-4:4),11);

  // time axis
  ctx.fillStyle=C.txt;ctx.textAlign='center';ctx.font='9px system-ui';
  var steps=Math.min(8,Math.floor(T_END/60)+1);
  for(var j=0;j<=steps;j++){
    var t=(T_END/steps)*j;
    ctx.fillText(fmt(t),tx(t),H-2);
  }
}

function findCurrent(){
  for(var i=0;i<CYCLES.length;i++){
    var c=CYCLES[i];
    if(imuNow>=c.s0&&imuNow<=c.s1)return c;
  }
  return null;
}

function el(id){return document.getElementById(id);}
function setText(id,v){var e=el(id);if(e)e.textContent=v;}
function setColor(id,v){var e=el(id);if(e)e.style.color=v;}

function updatePanel(){
  var c=findCurrent();
  var done=0,vdone=0;
  for(var i=0;i<CYCLES.length;i++){if(CYCLES[i].s1<=imuNow){done++;if(CYCLES[i].vp)vdone++;}}
  var eff=done>0?Math.round(vdone/done*100):0;
  setText('lv-imu',fmt(imuNow));
  setText('lv-vid',fmt(video.currentTime));
  setText('lv-done',done+' / '+CYCLES.length);
  setText('lv-valid',vdone+' ('+eff+'%)');
  if(c){
    var pct=Math.round((imuNow-c.s0)/(c.s1-c.s0)*100);
    setText('lv-cycle','#'+(c.id||'?')+' — '+c.dur.toFixed(1)+'s ('+pct+'%)');
    var st=c.vp?'✓ Carga válida':c.vf?'◎ Movimiento':'✗ Sin camión';
    var sc=c.vp?'#10b981':c.vf?'#f59e0b':'#ef4444';
    setText('lv-status',st);setColor('lv-status',sc);
    setText('lv-hmm',c.hmm||'—');
    setText('lv-conf',c.conf?c.conf.toFixed(2):'—');
  } else {
    setText('lv-cycle','— Tiempo muerto');
    setText('lv-status','⏸ Inactivo');setColor('lv-status','#64748b');
    setText('lv-hmm','—');setText('lv-conf','—');
  }
  // highlight table row
  document.querySelectorAll('.cycle-row').forEach(function(r){r.classList.remove('row-active');});
  if(c){
    var row=document.querySelector('.cycle-row[data-id="'+c.id+'"]');
    if(row){row.classList.add('row-active');row.scrollIntoView({block:'nearest',behavior:'smooth'});}
  }
}

function tick(){imuNow=vidToImu(video.currentTime);draw();updatePanel();}

video.addEventListener('timeupdate',tick);
video.addEventListener('seeked',tick);
video.addEventListener('play',function(){if(badge)badge.style.display='inline-block';});
video.addEventListener('pause',function(){if(badge)badge.style.display='none';});
video.addEventListener('ended',function(){if(badge)badge.style.display='none';});

// click timeline → seek
canvas.addEventListener('click',function(e){
  var rect=canvas.getBoundingClientRect();
  var rx=e.clientX-rect.left,W=rect.width,PAD=36;
  var t=((rx-PAD)/(W-PAD*2))*T_END;
  video.currentTime=imuToVid(Math.max(0,Math.min(T_END,t)));
});

// speed buttons
document.querySelectorAll('.spd-btn').forEach(function(b){
  b.addEventListener('click',function(){
    video.playbackRate=parseFloat(b.dataset.spd);
    document.querySelectorAll('.spd-btn').forEach(function(x){x.classList.remove('active');});
    b.classList.add('active');
  });
});

// camera switch
var camBtn=document.getElementById('cam-btn');
if(camBtn){
  camBtn.addEventListener('click',function(){
    var t=video.currentTime,playing=!video.paused;
    usingRight=!usingRight;
    video.src=usingRight?SRC_R:SRC_L;
    video.load();video.currentTime=t;
    if(playing)video.play().catch(function(){});
    camBtn.textContent='📷 '+(usingRight?'Ver Izq':'Ver Der');
  });
}

// click table row → seek
document.querySelectorAll('.cycle-row').forEach(function(row){
  row.addEventListener('click',function(){
    var s0=parseFloat(row.dataset.s0||'0');
    video.currentTime=imuToVid(s0);
    video.play().catch(function(){});
  });
  row.title='Click → ir a este ciclo';
});

// keyboard shortcuts
document.addEventListener('keydown',function(e){
  if(e.target.tagName==='INPUT'||e.target.tagName==='TEXTAREA')return;
  if(e.code==='Space'){e.preventDefault();video.paused?video.play():video.pause();}
  if(e.code==='ArrowRight')video.currentTime+=5;
  if(e.code==='ArrowLeft')video.currentTime-=5;
  if(e.key==='n'||e.key==='N'){
    var next=CYCLES.find(function(c){return c.s0>imuNow+0.1;});
    if(next)video.currentTime=imuToVid(next.s0);
  }
  if(e.key==='p'||e.key==='P'){
    var prev=[].concat(CYCLES).reverse().find(function(c){return c.s0<imuNow-0.5;});
    if(prev)video.currentTime=imuToVid(prev.s0);
  }
});

// resize
if(typeof ResizeObserver!=='undefined'){
  new ResizeObserver(resize).observe(canvas.parentElement);
} else {
  window.addEventListener('resize',resize);
}
resize();tick();
console.log('Mining Productivity 2.0 — '+CYCLES.length+' ciclos. Atajos: Space N P ←→');
})();
"""


# ── public API ────────────────────────────────────────────────────────────────

def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_cycles_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        pd.DataFrame(
            columns=["cycle_id", "start_s", "end_s", "duration_s",
                     "truck_right", "truck_left", "valid_cycle"]
        ).to_csv(path, index=False)
    else:
        pd.DataFrame(rows).to_csv(path, index=False)


def write_html_report(
    path: Path,
    summary: dict,
    cycles: list[dict],
    charts: dict[str, str] | None = None,
) -> None:
    kpi = summary.get("kpis", {})
    charts_data = charts or {}

    # ── BI KPIs ───────────────────────────────────────────────────────────
    operator_score = int(kpi.get("operator_score", 0))
    operator_level = str(kpi.get("operator_level", "—"))
    logistic_status = str(kpi.get("logistic_status", "—"))
    logistic_action = str(kpi.get("logistic_action", "—"))
    bi_alerts = list(kpi.get("bi_alerts", []))
    pred_cycles_hr = int(kpi.get("pred_cycles_hr", 0))
    pred_tons_hr = int(kpi.get("pred_tons_hr", 0))
    productive_min = float(kpi.get("productive_min", kpi.get("imu_active_time_s", 0) / 60))
    idle_min = float(kpi.get("idle_min", kpi.get("dead_time_s", 0) / 60))
    idle_pct = float(kpi.get("idle_pct", 0))
    n_valid_p = int(kpi.get("truck_load_cycles_count_precision", 0))
    n_total = int(kpi.get("cycles_total", 0))
    timeline_s = float(kpi.get("timeline_span_s", 0))
    imu_offset = float(kpi.get("imu_video_offset_s", 0))
    corr_peak = float(kpi.get("alignment_correlation_peak", 0))
    camera_mode = str(kpi.get("camera_mode", "both"))
    mean_combined = float(kpi.get("mean_combined_score", 0))

    # colours
    score_color = "#10b981" if operator_score > 80 else "#f59e0b" if operator_score > 60 else "#ef4444"
    if "Cuello" in logistic_status:
        ls_color, ls_bg = "#ef4444", "rgba(239,68,68,0.12)"
    elif "Sobre" in logistic_status:
        ls_color, ls_bg = "#f59e0b", "rgba(245,158,11,0.12)"
    else:
        ls_color, ls_bg = "#10b981", "rgba(16,185,129,0.12)"

    prod_pct = max(0.0, min(100.0, 100.0 - idle_pct))
    timeline_min = f"{timeline_s / 60:.1f}" if timeline_s > 0 else "—"

    # SVG score gauge
    r = 52
    circ = 2.0 * math.pi * r
    dash_off = circ * (1.0 - operator_score / 100.0)
    score_svg = (
        '<svg width="136" height="136" viewBox="0 0 136 136">'
        '<circle cx="68" cy="68" r="' + str(r) + '" fill="none" '
        'stroke="rgba(255,255,255,0.07)" stroke-width="10"/>'
        '<circle cx="68" cy="68" r="' + str(r) + '" fill="none" '
        'stroke="' + score_color + '" stroke-width="10"'
        ' stroke-dasharray="' + f"{circ:.2f}" + '" stroke-dashoffset="' + f"{dash_off:.2f}" + '"'
        ' stroke-linecap="round" transform="rotate(-90 68 68)"/>'
        '<text x="68" y="61" text-anchor="middle" fill="white" font-size="26" '
        'font-weight="800" font-family="system-ui,sans-serif">' + str(operator_score) + '</text>'
        '<text x="68" y="79" text-anchor="middle" fill="' + score_color + '" '
        'font-size="11" font-family="system-ui,sans-serif">' + _html_escape(operator_level) + '</text>'
        '<text x="68" y="94" text-anchor="middle" fill="rgba(255,255,255,0.3)" '
        'font-size="9" font-family="system-ui,sans-serif">/100</text>'
        '</svg>'
    )

    # narrative texts
    recs = summary.get("operator_recommendations", [])
    what_measured = _html_escape(str(summary.get("what_we_measured", "—")))
    what_said = _html_escape(str(summary.get("what_data_said", "—")))
    next_6h = _html_escape(str(summary.get("next_6h", "—")))
    logistic_action_e = _html_escape(logistic_action)
    alignment_method_e = _html_escape(str(kpi.get("alignment_method", kpi.get("alignment_mode", "—"))))
    camera_mode_e = _html_escape(camera_mode)
    imu_file_e = _html_escape(str(kpi.get("imu_input_file", "—")))
    windowed_method_e = _html_escape(str(kpi.get("windowed_method", "—")))

    recs_html = "".join("<li>" + _html_escape(str(r_)) + "</li>" for r_ in recs)
    alerts_html = _build_alerts_html(bi_alerts)

    # cycles JSON for JS
    cycles_json = _build_cycles_json(cycles)
    src_r = "../inputs/shovel_right.mp4"
    src_l = "../inputs/shovel_left.mp4"
    primary_src = src_l if camera_mode == "left" else src_r

    body_parts = [
        _s_header(timeline_min, n_valid_p, n_total),
        "<main>",
        _s_hero(score_svg, score_color, operator_level, productive_min, idle_min,
                prod_pct, n_valid_p, n_total, pred_cycles_hr, pred_tons_hr, mean_combined),
        _s_ops(logistic_status, logistic_action_e, ls_color, ls_bg,
               idle_pct, n_total, n_valid_p, bi_alerts, alerts_html),
        _s_live(primary_src, src_r, src_l, camera_mode),
        _s_charts(_build_charts_premium(charts_data)),
        _s_jury(what_measured, what_said, logistic_action_e,
                n_valid_p, n_total, idle_min, operator_score, next_6h),
        _s_cycles(_build_rows_html(cycles), len(cycles)),
        _s_tech(kpi, recs_html, alignment_method_e, corr_peak, imu_offset,
                camera_mode_e, imu_file_e, windowed_method_e),
        "</main>",
        '<div class="foot">Mining Productivity 2.0 &mdash; '
        "Jebi Hackathon 2026 &middot; Grupo 03 &middot; "
        "YOLOv8n + IMU (HMM + changepoints + windowed alignment + imu_features)</div>",
        _build_js(cycles_json, timeline_s, imu_offset, src_r, src_l, camera_mode),
    ]

    html = (
        "<!doctype html>\n<html lang=\"es\">\n<head>\n"
        "<meta charset=\"utf-8\"/>\n"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"/>\n"
        "<title>Mining Productivity 2.0 &mdash; Hitachi EX-5600</title>\n"
        "<style>" + _CSS + "</style>\n"
        "</head>\n<body>\n"
        + "\n".join(body_parts)
        + "\n</body>\n</html>"
    )
    path.write_text(html, encoding="utf-8")


# ── section builders ──────────────────────────────────────────────────────────

def _s_header(timeline_min: str, n_valid_p: int, n_total: int) -> str:
    valid_pct = f"{100 * n_valid_p / n_total:.0f}%" if n_total > 0 else "—"
    return (
        '<header class="hdr"><div class="hdr-inner">'
        '<div><div class="hdr-title">MINING PRODUCTIVITY <span class="acc">2.0</span></div>'
        '<div class="hdr-sub">Pala Hitachi EX-5600 &nbsp;&middot;&nbsp; Jebi Hackathon 2026 &nbsp;&middot;&nbsp; Grupo 03</div></div>'
        '<div class="hdr-pills">'
        '<span class="pill">IMU + YOLOv8 + HMM</span>'
        '<span class="pill pill-green">&#9679;&nbsp;Reporte Final</span>'
        '<span class="pill pill-blue">Sesi&oacute;n: ' + _html_escape(timeline_min) + ' min</span>'
        '<span class="pill">Cargas: ' + str(n_valid_p) + '/' + str(n_total) + ' (' + valid_pct + ')</span>'
        '</div></div></header>'
    )


def _s_hero(
    score_svg: str, score_color: str, operator_level: str,
    productive_min: float, idle_min: float, prod_pct: float,
    n_valid_p: int, n_total: int,
    pred_cycles_hr: int, pred_tons_hr: int,
    mean_combined: float,
) -> str:
    valid_pct_str = f"{100 * n_valid_p / n_total:.1f}%" if n_total > 0 else "—"
    idle_pct = 100.0 - prod_pct

    if idle_pct > 30:
        idle_msg = "&#9650; Tiempo muerto elevado &mdash; posible espera de camiones"
        idle_clr = "#ef4444"
    elif idle_pct < 5:
        idle_msg = "&#9660; Tiempo muerto muy bajo &mdash; posible saturaci&oacute;n"
        idle_clr = "#f59e0b"
    else:
        idle_msg = "&#10003; Balance dentro del rango normal"
        idle_clr = "#10b981"

    return (
        "<section>"
        '<div class="sec-lbl">Performance del Operador</div>'
        '<div class="hero">'
        # Score gauge
        '<div class="score-card"><div class="c-lbl">Operator Score</div>' + score_svg + '</div>'
        # Time breakdown
        '<div class="card">'
        '<div class="stripe" style="background:linear-gradient(90deg,#10b981,#059669)"></div>'
        '<div class="c-lbl">Tiempo Productivo vs Muerto</div>'
        '<div class="t-row">'
        '<div><span class="t-prod">' + f"{productive_min:.1f}" + '</span><span class="t-lbl">min activo</span></div>'
        '<div><span class="t-idle">' + f"{idle_min:.1f}" + '</span><span class="t-lbl">min muerto</span></div>'
        '</div>'
        '<div class="t-bar"><div class="t-fill" style="width:' + f"{prod_pct:.1f}" + '%"></div></div>'
        '<div class="c-sub" style="color:' + idle_clr + ';font-weight:600;margin-top:4px">' + idle_msg + '</div>'
        '</div>'
        # Valid cycles
        '<div class="card">'
        '<div class="stripe" style="background:linear-gradient(90deg,#3b82f6,#2563eb)"></div>'
        '<div class="c-lbl">Ciclos con Cami&oacute;n Validado</div>'
        '<div class="c-val">' + str(n_valid_p) + '<span class="c-unit">/ ' + str(n_total) + '</span></div>'
        '<div class="c-sub">Precisi&oacute;n: <strong style="color:#3b82f6">' + valid_pct_str + '</strong> &nbsp;&bull;&nbsp; '
        'Score combinado: <strong style="color:#8b5cf6">' + f"{mean_combined:.2f}" + '</strong></div>'
        '</div>'
        # Prediction
        '<div class="card">'
        '<div class="stripe" style="background:linear-gradient(90deg,#8b5cf6,#7c3aed)"></div>'
        '<div class="c-lbl">Proyecci&oacute;n 1 Hora</div>'
        '<div class="pred-rows">'
        '<div class="pred-item"><span class="pred-val">' + str(pred_cycles_hr) + '</span><span class="pred-unit">ciclos/hr</span></div>'
        '<div class="pred-item"><span class="pred-val" style="color:#8b5cf6">~' + str(pred_tons_hr) + '</span><span class="pred-unit">ton/hr</span></div>'
        '</div>'
        '<div class="pred-note">* Extrapolaci&oacute;n lineal. 60 ton/cuch&aacute;ron (EX-5600 nominal).</div>'
        '</div>'
        '</div></section>'
    )


def _s_ops(
    logistic_status: str, logistic_action_e: str, ls_color: str, ls_bg: str,
    idle_pct: float, n_total: int, n_valid_p: int,
    bi_alerts: list[dict], alerts_html: str,
) -> str:
    alert_count = len(bi_alerts)
    badge_cls = "al-badge-red" if alert_count > 0 else "al-badge-green"
    badge_txt = str(alert_count) + (" alertas" if alert_count != 1 else " alerta")
    return (
        "<section>"
        '<div class="sec-lbl">Estado Operativo</div>'
        '<div class="ops">'
        # Logistics
        '<div class="card"><div class="c-lbl">Log&iacute;stica de Flota</div>'
        '<div class="ls-badge" style="background:' + ls_bg + ';border-color:' + ls_color + ';color:' + ls_color + '">'
        '&#11044;&nbsp;' + _html_escape(logistic_status) + '</div>'
        '<div class="ls-action" style="border-left-color:' + ls_color + '">' + logistic_action_e + '</div>'
        '<div class="ls-stats">'
        '<div><span class="ls-stat-lbl">Tiempo muerto</span><strong class="ls-stat-val">' + f"{idle_pct:.1f}" + '%</strong></div>'
        '<div><span class="ls-stat-lbl">Ciclos IMU</span><strong class="ls-stat-val">' + str(n_total) + '</strong></div>'
        '<div><span class="ls-stat-lbl">Cargas</span><strong class="ls-stat-val">' + str(n_valid_p) + '</strong></div>'
        '</div></div>'
        # Alerts
        '<div class="card">'
        '<div class="al-hdr"><div class="c-lbl" style="margin:0">Alertas Operativas <small style="font-size:9px;color:var(--muted);font-style:italic">(copiloto)</small></div>'
        '<span class="al-badge ' + badge_cls + '">' + badge_txt + '</span></div>'
        '<div class="al-scroll">' + alerts_html + '</div>'
        '<small style="color:var(--muted);font-size:10px;margin-top:8px;display:block">'
        '* En producci&oacute;n: alertas en tiempo real en pantalla de cabina.</small>'
        '</div>'
        '</div></section>'
    )


def _build_alerts_html(bi_alerts: list[dict]) -> str:
    if not bi_alerts:
        return (
            '<div class="no-alerts">'
            '<div style="font-size:28px;margin-bottom:6px">&#10003;</div>'
            "No se detectaron anomal&iacute;as operativas en esta sesi&oacute;n."
            "</div>"
        )
    parts = []
    for a in bi_alerts:
        severity = str(a.get("severity", "medium"))
        cls = "al-high" if severity == "high" else "al-med"
        parts.append(
            '<div class="al-item ' + cls + '">'
            '<div class="al-row">'
            '<span class="al-type">' + _html_escape(str(a.get("type", ""))) + '</span>'
            '<span class="al-time">T=' + _html_escape(str(a.get("time", ""))) + '</span>'
            '</div>'
            '<div class="al-msg">' + _html_escape(str(a.get("msg", ""))) + '</div>'
            '</div>'
        )
    return "".join(parts)


def _s_live(primary_src: str, src_r: str, src_l: str, camera_mode: str) -> str:
    is_right = camera_mode != "left"
    cam_btn_label = "Ver Izq" if is_right else "Ver Der"
    return (
        "<section>"
        '<div class="sec-lbl">'
        'An&aacute;lisis en Vivo'
        '&nbsp;<span id="live-badge">&#9679; LIVE</span>'
        '</div>'
        '<div class="live-grid">'
        # Video player
        '<div>'
        '<div class="vid-outer">'
        '<video id="mpv" controls playsinline preload="metadata">'
        '<source src="' + _html_escape(primary_src) + '" type="video/mp4">'
        'Tu navegador no soporta video HTML5.'
        '</video>'
        '</div>'
        '<div class="vid-bar">'
        '<span style="font-size:11px;color:var(--muted);margin-right:4px">Velocidad:</span>'
        '<button class="vid-btn spd-btn" data-spd="0.25">0.25x</button>'
        '<button class="vid-btn spd-btn" data-spd="0.5">0.5x</button>'
        '<button class="vid-btn spd-btn active" data-spd="1">1x</button>'
        '<button class="vid-btn spd-btn" data-spd="2">2x</button>'
        '<button class="vid-btn spd-btn" data-spd="4">4x</button>'
        '<button class="vid-btn" id="cam-btn" style="margin-left:auto">&#128247; ' + _html_escape(cam_btn_label) + '</button>'
        '</div>'
        '<div class="vid-hint">'
        '<kbd>Space</kbd> Play/Pause &nbsp;'
        '<kbd>&#8592;&#8594;</kbd> &plusmn;5s &nbsp;'
        '<kbd>N</kbd> Sig. ciclo &nbsp;'
        '<kbd>P</kbd> Ant. ciclo'
        '</div>'
        '</div>'
        # Live info panel
        '<div>'
        '<div class="lc">'
        '<div class="lc-title">Ciclo en Curso</div>'
        '<div id="lv-status">&#9646; Inactivo</div>'
        '<div class="lv-row"><span class="lv-lbl">Ciclo</span><span id="lv-cycle" class="lv-val">—</span></div>'
        '<div class="lv-row"><span class="lv-lbl">Tiempo IMU</span><span id="lv-imu" class="lv-val">0:00</span></div>'
        '<div class="lv-row"><span class="lv-lbl">Tiempo Video</span><span id="lv-vid" class="lv-val">0:00</span></div>'
        '<div class="lv-row"><span class="lv-lbl">Estado HMM</span><span id="lv-hmm" class="lv-val">—</span></div>'
        '<div class="lv-row"><span class="lv-lbl">Conf. IMU</span><span id="lv-conf" class="lv-val">—</span></div>'
        '</div>'
        '<div class="lc">'
        '<div class="lc-title">Progreso Sesi&oacute;n</div>'
        '<div class="lv-row"><span class="lv-lbl">Completados</span><span id="lv-done" class="lv-val">0</span></div>'
        '<div class="lv-row"><span class="lv-lbl">V&aacute;lidos (prec.)</span><span id="lv-valid" class="lv-val">0 (0%)</span></div>'
        '</div>'
        '</div>'
        '</div>'
        # Interactive timeline
        '<div class="tl-outer">'
        '<div class="tl-hdr">'
        '<span class="sec-lbl" style="margin:0">Timeline Interactivo &mdash; click para navegar</span>'
        '<span style="font-size:10px;color:var(--muted)">Fila superior: ciclos &nbsp;&bull;&nbsp; Fila inferior: progreso</span>'
        '</div>'
        '<div><canvas id="tl-canvas"></canvas></div>'
        '<div class="tl-legend">'
        '<div class="tl-leg"><div class="tl-dot" style="background:#10b981"></div>Carga v&aacute;lida</div>'
        '<div class="tl-leg"><div class="tl-dot" style="background:#f59e0b"></div>Movimiento detectado</div>'
        '<div class="tl-leg"><div class="tl-dot" style="background:#ef4444"></div>Sin cami&oacute;n</div>'
        '<div class="tl-leg"><div class="tl-dot" style="background:#374151"></div>Tiempo muerto</div>'
        '</div>'
        '</div>'
        '</section>'
    )


def _s_charts(charts_html: str) -> str:
    return (
        "<section>"
        '<div class="sec-lbl">An&aacute;lisis T&eacute;cnico (Gr&aacute;ficos)</div>'
        '<div class="cg">' + charts_html + "</div>"
        "</section>"
    )


def _build_charts_premium(charts_data: dict) -> str:
    if not charts_data:
        return (
            '<div class="no-charts">'
            "Gr&aacute;ficos no disponibles (matplotlib no instalado o sin datos)."
            "</div>"
        )
    wide = {"imu_timeline", "timeline_gantt", "sync_chart"}
    order = ["imu_timeline", "duration_hist", "timeline_gantt", "validation_bars", "sync_chart"]
    parts = []
    for name in order:
        b64 = charts_data.get(name)
        if not b64:
            continue
        title = _html_escape(CHART_TITLES.get(name, name))
        note = _html_escape(CHART_NOTES.get(name, ""))
        extra = " cwide" if name in wide else ""
        note_html = '<p class="cc-note">' + note + "</p>" if note else ""
        parts.append(
            '<div class="cc' + extra + '"><h3>' + title + '</h3>'
            '<img src="data:image/png;base64,' + b64 + '" alt="' + title + '" loading="lazy"/>'
            + note_html + "</div>"
        )
    return "".join(parts) or '<div class="no-charts">Sin gr&aacute;ficos generados.</div>'


def _s_jury(
    what_measured: str, what_said: str, logistic_action_e: str,
    n_valid_p: int, n_total: int, idle_min: float,
    operator_score: int, next_6h: str,
) -> str:
    return (
        "<section>"
        '<div class="sec-lbl">Respuestas al Jurado</div>'
        '<div class="jg">'
        '<div class="jc"><div class="jq">1. &iquest;Qu&eacute; midieron y c&oacute;mo?</div>'
        '<div class="ja">' + what_measured + '</div></div>'
        '<div class="jc"><div class="jq">2. &iquest;Qu&eacute; dicen los datos?</div>'
        '<div class="ja">' + what_said + '</div></div>'
        '<div class="jc"><div class="jq">3. Recomendaci&oacute;n al operador / mina</div>'
        '<div class="ja"><strong>Log&iacute;stica:</strong> ' + logistic_action_e + '<br/><br/>'
        '<strong>Operador (score ' + str(operator_score) + '/100):</strong> '
        'Revisar alertas de precisi&oacute;n y anomal&iacute;as IMU detectadas en la sesi&oacute;n.'
        '</div></div>'
        '<div class="jc"><div class="jq">4. &iquest;Con 6 horas m&aacute;s?</div>'
        '<div class="ja">' + next_6h + '</div></div>'
        '</div></section>'
    )


def _s_cycles(rows_html: str, total: int) -> str:
    shown = min(total, 200)
    caption = f"{shown} de {total} ciclos" if total > 200 else f"{total} ciclos"
    return (
        "<section>"
        '<div class="sec-lbl">Ciclos Detectados &mdash; ' + caption + " (click fila &rarr; saltar en video)</div>"
        '<div class="tbl-wrap"><table>'
        "<thead><tr>"
        "<th>ID</th><th>Inicio&nbsp;(s)</th><th>Fin&nbsp;(s)</th><th>Dur.&nbsp;(s)</th>"
        "<th>V&aacute;lido</th><th>Prec.</th><th>IMU Valid</th><th>HMM</th>"
        "<th>IMU Conf</th><th>Score</th><th>Cami&oacute;n D</th><th>t&nbsp;video</th>"
        "</tr></thead>"
        "<tbody>" + rows_html + "</tbody>"
        "</table></div></section>"
    )


def _s_tech(
    kpi: dict, recs_html: str, alignment_method_e: str,
    corr_peak: float, imu_offset: float,
    camera_mode_e: str, imu_file_e: str, windowed_method_e: str,
) -> str:
    def _item(label: str, val: str) -> str:
        return (
            '<div class="tk-item">'
            '<div class="tk-lbl">' + label + "</div>"
            '<div class="tk-val">' + val + "</div></div>"
        )
    tech = (
        _item("Archivo IMU", imu_file_e)
        + _item("M&eacute;todo alineaci&oacute;n", alignment_method_e)
        + _item("M&eacute;todo ventanado", windowed_method_e)
        + _item("Offset IMU&rarr;video", f"{imu_offset:+.4f} s")
        + _item("Corr. global", f"{corr_peak:.4f}")
        + _item("Corr. ventanada media", str(round(float(kpi.get("windowed_correlation_mean", 0)), 4)))
        + _item("N ventanas usadas", str(kpi.get("windowed_n_windows", "—")))
        + _item("C&aacute;mara activa", camera_mode_e)
        + _item("Ciclos IMU totales", str(kpi.get("cycles_total", "—")))
        + _item("Ciclos IMU v&aacute;lidos", str(kpi.get("imu_valid_cycles", "—")))
        + _item("Anomal&iacute;as IMU", str(kpi.get("anomaly_cycles", "—")))
        + _item("Score comb. medio", str(round(float(kpi.get("mean_combined_score", 0)), 3)))
        + _item("Conf. IMU media", str(round(float(kpi.get("mean_imu_confidence", 0)), 3)))
        + _item("Timeline total", str(round(float(kpi.get("timeline_span_s", 0)))) + " s")
        + _item("Muestras IMU", str(kpi.get("imu_samples", "—")))
        + _item("Filtro dur. seg.", str(kpi.get("min_segment_s", "")) + "–" + str(kpi.get("max_segment_s", "")) + " s")
    )
    return (
        "<section>"
        '<div class="sec-lbl">Par&aacute;metros T&eacute;cnicos</div>'
        '<div class="tk-grid">' + tech + "</div>"
        '<div class="sec-lbl" style="margin-top:18px">Recomendaciones del Sistema</div>'
        '<ul class="recs">' + recs_html + "</ul>"
        "</section>"
    )


# ── row builder ───────────────────────────────────────────────────────────────

def _build_rows_html(cycles: list[dict]) -> str:
    def _tag(v: object) -> str:
        sv = str(v).lower()
        if sv == "true":
            return '<span class="tag tag-t">S&iacute;</span>'
        if sv == "false":
            return '<span class="tag tag-f">No</span>'
        return '<span class="tag tag-n">' + _html_escape(str(v)) + "</span>"

    parts = []
    for r in cycles[:200]:
        cid = str(r.get("cycle_id", ""))
        s0 = round(float(r.get("start_s", 0)), 2)
        t_vid = r.get("video_mid_track_s", r.get("video_mid_right_s", ""))
        parts.append(
            '<tr class="cycle-row" data-id="' + _html_escape(cid) + '"'
            ' data-s0="' + str(s0) + '">'
            "<td>" + _html_escape(cid) + "</td>"
            "<td>" + str(s0) + "</td>"
            "<td>" + str(round(float(r.get("end_s", 0)), 2)) + "</td>"
            "<td>" + str(round(float(r.get("duration_s", 0)), 2)) + "</td>"
            "<td>" + _tag(r.get("valid_cycle", "")) + "</td>"
            "<td>" + _tag(r.get("valid_cycle_precision", "")) + "</td>"
            "<td>" + _tag(r.get("imu_valid_cycle", "")) + "</td>"
            '<td class="n-mono">' + _html_escape(str(r.get("hmm_state_name", ""))) + "</td>"
            "<td>" + str(round(float(r.get("imu_confidence", 0)), 2)) + "</td>"
            "<td>" + str(round(float(r.get("combined_cycle_score", 0)), 2)) + "</td>"
            "<td>" + _tag(r.get("truck_right", "")) + "</td>"
            "<td>" + str(t_vid) + "</td>"
            "</tr>"
        )
    return "".join(parts)


# ── JS builder ────────────────────────────────────────────────────────────────

def _build_cycles_json(cycles: list[dict]) -> str:
    slim = []
    for c in cycles:
        slim.append({
            "id": str(c.get("cycle_id", "")),
            "s0": round(float(c.get("start_s", 0)), 2),
            "s1": round(float(c.get("end_s", 0)), 2),
            "dur": round(float(c.get("duration_s", 0)), 2),
            "vp": bool(c.get("valid_cycle_precision")),
            "vf": bool(c.get("valid_cycle")),
            "hmm": str(c.get("hmm_state_name", "")),
            "conf": round(float(c.get("imu_confidence", 0)), 3),
        })
    return json.dumps(slim, separators=(",", ":"), ensure_ascii=False)


def _build_js(
    cycles_json: str,
    timeline_end: float,
    imu_offset: float,
    src_r: str,
    src_l: str,
    camera_mode: str,
) -> str:
    js = _JS_TEMPLATE
    js = js.replace("__CYCLES__", cycles_json)
    js = js.replace("__T_END__", str(round(timeline_end, 3)))
    js = js.replace("__V_OFF__", str(round(imu_offset, 4)))
    js = js.replace("__SRC_R__", src_r)
    js = js.replace("__SRC_L__", src_l)
    js = js.replace("__CAM_MODE__", camera_mode)
    return "<script>" + js + "</script>"


# ── utils ─────────────────────────────────────────────────────────────────────

def _html_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _build_kpi_html(kpi: dict) -> str:
    """Kept for backwards compatibility."""
    items = [
        ("Ciclos IMU detectados", str(kpi.get("cycles_total", 0))),
        ("Ciclos v\u00e1lidos IMU", str(kpi.get("imu_valid_cycles", "n/a"))),
        ("Score combinado medio", str(round(float(kpi.get("mean_combined_score", 0)), 3))),
        ("Tiempo activo IMU", str(round(float(kpi.get("imu_active_time_s", 0)))) + "s"),
        ("Tiempo muerto", str(round(float(kpi.get("dead_time_s", 0)))) + "s"),
        ("Cargas con cami\u00f3n", str(kpi.get("truck_load_cycles_count_precision", 0))),
        ("Offset IMU\u2192video", str(round(float(kpi.get("imu_video_offset_s", 0)), 3)) + "s"),
        ("Correlaci\u00f3n alineaci\u00f3n", str(round(float(kpi.get("alignment_correlation_peak", 0)), 3))),
    ]
    return "".join(
        '<div class="card"><b>' + label + '</b><div class="val">' + val + "</div></div>\n"
        for label, val in items
    )
