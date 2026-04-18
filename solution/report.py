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


# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
_CSS = """
:root{
  --bg:#0a0e1a;--bg2:#111827;--bg3:#1a2234;--bg4:#1e293b;--bg5:#243044;
  --border:rgba(255,255,255,0.07);--border2:rgba(255,255,255,0.13);
  --text:#e2e8f0;--muted:#64748b;--dim:#94a3b8;
  --green:#10b981;--blue:#3b82f6;--amber:#f59e0b;--red:#ef4444;--purple:#8b5cf6;
  --sidebar:220px;--vbar:230px;--hdr:52px
}
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%}
body{
  background:var(--bg);color:var(--text);
  font-family:system-ui,-apple-system,'Segoe UI',Helvetica,sans-serif;
  line-height:1.5;overflow:hidden;
  display:grid;
  grid-template-rows:var(--hdr) 1fr var(--vbar);
  grid-template-columns:var(--sidebar) 1fr;
  grid-template-areas:"hdr hdr" "side main" "vbar vbar"
}

/* ── TOP HEADER ── */
.hdr{
  grid-area:hdr;background:linear-gradient(135deg,#0c1120 0%,#111827 100%);
  border-bottom:1px solid var(--border2);padding:0 20px;
  display:flex;align-items:center;justify-content:space-between;gap:12px;
  position:relative;z-index:10
}
.hdr-brand{display:flex;align-items:center;gap:12px}
.hdr-logo{font-size:17px;font-weight:800;letter-spacing:-.4px;color:#fff;white-space:nowrap}
.hdr-logo .acc{color:var(--green)}
.hdr-sub{font-size:11px;color:var(--muted)}
.hdr-pills{display:flex;gap:6px;flex-wrap:wrap}
.pill{background:rgba(255,255,255,0.05);border:1px solid var(--border2);
  border-radius:20px;padding:2px 9px;font-size:11px;color:var(--dim);white-space:nowrap}
.pill-g{border-color:var(--green);color:var(--green)}
.pill-b{border-color:var(--blue);color:var(--blue)}
#live-dot{display:none;width:7px;height:7px;border-radius:50%;background:var(--red);
  animation:lpulse 1.2s ease-in-out infinite}
@keyframes lpulse{0%,100%{opacity:1}50%{opacity:.3}}

/* ── SIDEBAR ── */
.sidebar{
  grid-area:side;background:var(--bg2);border-right:1px solid var(--border);
  overflow-y:auto;padding:16px 8px;display:flex;flex-direction:column;gap:2px
}
.nav-section{font-size:9px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;
  color:var(--muted);padding:10px 10px 4px}
.nav-item{display:flex;align-items:center;gap:9px;padding:8px 10px;border-radius:8px;
  cursor:pointer;transition:all .15s;color:var(--dim);font-size:13px;user-select:none}
.nav-item:hover{background:var(--bg3);color:var(--text)}
.nav-item.active{background:rgba(59,130,246,.15);color:var(--blue);font-weight:600}
.nav-item.active .nav-icon{color:var(--blue)}
.nav-icon{font-size:15px;width:20px;text-align:center;flex-shrink:0}
.nav-sep{height:1px;background:var(--border);margin:8px 4px}

/* ── MAIN CONTENT ── */
.main{
  grid-area:main;overflow-y:auto;padding:22px 24px;
  scrollbar-width:thin;scrollbar-color:rgba(255,255,255,.1) transparent
}
.main::-webkit-scrollbar{width:5px}
.main::-webkit-scrollbar-thumb{background:rgba(255,255,255,.1);border-radius:3px}

.panel{display:none}
.panel.active{display:block}
.sec-lbl{font-size:10px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;
  color:var(--muted);margin-bottom:12px}

/* ── CARDS ── */
.card{background:var(--bg2);border:1px solid var(--border);border-radius:14px;
  padding:18px;position:relative;overflow:hidden;transition:border-color .18s}
.card:hover{border-color:var(--border2)}
.c-lbl{font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase;
  color:var(--muted);margin-bottom:7px}
.c-val{font-size:30px;font-weight:800;line-height:1;color:#fff}
.c-unit{font-size:12px;font-weight:400;color:var(--muted);margin-left:3px}
.c-sub{font-size:12px;color:var(--dim);margin-top:4px}
.stripe{position:absolute;top:0;left:0;right:0;height:3px;border-radius:14px 14px 0 0}

/* ── HERO GRID (Dashboard) ── */
.hero{display:grid;grid-template-columns:154px 1fr 1fr 1fr;gap:10px;margin-bottom:16px}
@media(max-width:900px){.hero{grid-template-columns:1fr 1fr}}
.score-card{display:flex;flex-direction:column;align-items:center;justify-content:center;
  text-align:center;background:var(--bg2);border:1px solid var(--border);
  border-radius:14px;padding:16px 10px;transition:border-color .18s}
.score-card:hover{border-color:var(--border2)}
.t-bar{height:5px;border-radius:3px;background:var(--bg4);margin:8px 0 6px;overflow:hidden}
.t-fill{height:100%;border-radius:3px;background:linear-gradient(90deg,var(--green),#059669)}
.t-row{display:flex;justify-content:space-between;align-items:baseline}
.t-prod{font-size:20px;font-weight:800;color:var(--green)}
.t-idle{font-size:20px;font-weight:800;color:var(--red)}
.t-lbl{font-size:10px;color:var(--muted);margin-left:2px}
.pred-rows{display:flex;flex-direction:column;gap:5px;margin-top:4px}
.pred-val{font-size:24px;font-weight:800;color:#fff;line-height:1}
.pred-unit{font-size:11px;color:var(--muted)}
.pred-note{font-size:10px;color:var(--muted);margin-top:4px;font-style:italic;line-height:1.35}

/* live counter cards */
.live-kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:10px;margin-bottom:16px}
.lk-card{background:var(--bg2);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.lk-label{font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase;color:var(--muted);margin-bottom:4px}
.lk-val{font-size:26px;font-weight:800;color:#fff;line-height:1}
.lk-sub{font-size:11px;color:var(--dim);margin-top:3px}

/* ── OPS GRID ── */
.ops{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:16px}
@media(max-width:800px){.ops{grid-template-columns:1fr}}
.ls-badge{display:inline-flex;align-items:center;gap:6px;padding:4px 12px;
  border-radius:20px;font-size:13px;font-weight:700;margin-bottom:7px;border:1px solid}
.ls-action{font-size:13px;color:var(--dim);line-height:1.65;background:var(--bg3);
  padding:9px 12px;border-radius:8px;border-left:3px solid;margin-top:7px}
.ls-stats{display:flex;gap:18px;margin-top:10px;flex-wrap:wrap}
.ls-stat-lbl{font-size:10px;text-transform:uppercase;letter-spacing:1px;
  color:var(--muted);display:block;margin-bottom:1px}
.ls-stat-val{font-size:18px;font-weight:700;color:#fff;display:block}
.al-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:9px}
.al-badge{border-radius:10px;padding:2px 7px;font-size:11px;font-weight:700}
.al-badge-red{background:var(--red);color:#fff}
.al-badge-green{background:var(--green);color:#fff}
.al-scroll{display:flex;flex-direction:column;gap:5px;max-height:220px;overflow-y:auto;padding-right:3px}
.al-scroll::-webkit-scrollbar{width:3px}
.al-scroll::-webkit-scrollbar-thumb{background:rgba(255,255,255,.12);border-radius:2px}
.al-item{background:var(--bg3);border-radius:7px;padding:7px 11px;border-left:3px solid;
  display:flex;flex-direction:column;gap:2px}
.al-row{display:flex;justify-content:space-between;align-items:center}
.al-type{font-size:12px;font-weight:700}
.al-time{font-size:11px;color:var(--muted);font-family:'Courier New',monospace}
.al-msg{font-size:12px;color:var(--dim);line-height:1.4}
.al-high{border-left-color:var(--red)}.al-high .al-type{color:var(--red)}
.al-med{border-left-color:var(--amber)}.al-med .al-type{color:var(--amber)}
.no-alerts{text-align:center;padding:24px 14px;color:var(--muted);font-size:13px}

/* ── LIVE IMU CHART (Señal en Vivo) ── */
.imu-chart-wrap{background:var(--bg2);border:1px solid var(--border);border-radius:14px;
  padding:14px;margin-bottom:12px}
.imu-chart-wrap h3{font-size:12px;font-weight:600;color:var(--dim);margin-bottom:10px}
#imu-canvas-full{display:block;width:100%;border-radius:6px;cursor:crosshair}
#imu-canvas-zoom{display:block;width:100%;border-radius:6px;margin-top:8px}
.imu-legend{display:flex;gap:14px;margin-top:7px;flex-wrap:wrap}
.imu-leg{display:flex;align-items:center;gap:5px;font-size:11px;color:var(--muted)}
.imu-dot{width:10px;height:10px;border-radius:2px;flex-shrink:0}

/* cycle detail card */
.cy-detail{background:var(--bg2);border:1px solid var(--border);border-radius:14px;padding:14px}
.cy-detail-title{font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase;
  color:var(--muted);margin-bottom:10px}
#cy-status-big{font-size:18px;font-weight:800;margin-bottom:10px;color:var(--dim)}
.cy-row{display:flex;justify-content:space-between;align-items:baseline;
  padding:5px 0;border-bottom:1px solid var(--border)}
.cy-row:last-child{border-bottom:none}
.cy-lbl{font-size:12px;color:var(--muted)}
.cy-val{font-size:13px;font-weight:700;color:var(--text);font-family:'Courier New',monospace}
.two-col{display:grid;grid-template-columns:1fr 280px;gap:12px;align-items:start}
@media(max-width:860px){.two-col{grid-template-columns:1fr}}

/* ── CHARTS (Análisis) ── */
.cg{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.cg .cwide{grid-column:1/-1}
@media(max-width:740px){.cg{grid-template-columns:1fr}}
.cc{background:var(--bg2);border:1px solid var(--border);border-radius:12px;
  padding:14px;overflow:hidden;transition:border-color .18s}
.cc:hover{border-color:var(--border2)}
.cc h3{font-size:12px;font-weight:600;color:var(--dim);margin-bottom:9px}
.cc img{width:100%;border-radius:6px;display:block}
.cc-note{margin-top:7px;font-size:11px;color:var(--muted);line-height:1.5;
  background:var(--bg3);padding:6px 9px;border-radius:5px;border-left:2px solid var(--blue)}
.no-charts{text-align:center;padding:30px;color:var(--muted);
  background:var(--bg2);border:1px solid var(--border);border-radius:12px;grid-column:1/-1}

/* ── TABLE ── */
.tbl-wrap{overflow-x:auto;border-radius:10px;border:1px solid var(--border)}
.tbl-wrap table{width:100%;border-collapse:collapse;font-size:12px}
.tbl-wrap thead tr{background:var(--bg3)}
.tbl-wrap th{padding:8px 11px;text-align:left;font-size:10px;font-weight:700;
  text-transform:uppercase;letter-spacing:.8px;color:var(--muted);
  white-space:nowrap;border-bottom:1px solid var(--border2)}
.tbl-wrap td{padding:6px 11px;border-bottom:1px solid var(--border);color:var(--dim)}
.tbl-wrap tr:last-child td{border-bottom:none}
.cycle-row{cursor:pointer}
.cycle-row:hover td{background:var(--bg4)!important}
.cycle-row.row-active td{background:rgba(59,130,246,.13)!important;
  box-shadow:inset 2px 0 0 var(--blue)}
.tag{display:inline-block;padding:1px 6px;border-radius:7px;font-size:11px;font-weight:600}
.tag-t{background:rgba(16,185,129,.13);color:#10b981}
.tag-f{background:rgba(239,68,68,.1);color:#ef4444}
.tag-n{background:rgba(100,116,139,.1);color:#64748b}
.n-mono{font-family:'Courier New',monospace}

/* ── TECH ── */
.tk-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
  gap:8px;margin-top:10px}
.tk-item{background:var(--bg2);border:1px solid var(--border);border-radius:8px;padding:9px 12px}
.tk-lbl{font-size:10px;text-transform:uppercase;letter-spacing:1px;color:var(--muted);margin-bottom:2px}
.tk-val{font-size:12px;font-weight:700;color:var(--text);font-family:'Courier New',monospace;word-break:break-all}
.recs{list-style:none;display:flex;flex-direction:column;gap:5px;margin-top:9px}
.recs li{background:var(--bg3);padding:7px 11px;border-radius:6px;
  font-size:12px;color:var(--dim);border-left:2px solid var(--blue);line-height:1.5}

/* ── PERSISTENT VIDEO BAR ── */
.vbar{
  grid-area:vbar;background:var(--bg2);border-top:1px solid var(--border2);
  display:grid;grid-template-columns:300px 1fr 260px;gap:0;
  overflow:hidden;position:relative;z-index:10
}
.vbar-video{border-right:1px solid var(--border);position:relative;background:#000;flex-shrink:0}
.vbar-video video{width:100%;height:100%;object-fit:contain;display:block;background:#000}
.vbar-vid-controls{
  position:absolute;bottom:0;left:0;right:0;
  background:linear-gradient(transparent,rgba(0,0,0,.8));
  padding:6px 8px;display:flex;gap:5px;align-items:center;flex-wrap:wrap
}
.vbar-btn{background:rgba(255,255,255,.1);border:1px solid rgba(255,255,255,.15);
  border-radius:5px;color:var(--dim);font-size:11px;padding:2px 7px;cursor:pointer;
  transition:all .12s;font-family:inherit}
.vbar-btn:hover,.vbar-btn.active{background:var(--blue);border-color:var(--blue);color:#fff}
kbd{background:var(--bg4);border:1px solid var(--border2);border-radius:3px;
  padding:1px 4px;font-family:'Courier New',monospace;font-size:10px;color:var(--dim)}

.vbar-timeline{padding:10px 14px;display:flex;flex-direction:column;gap:6px;overflow:hidden}
.vbar-tl-header{display:flex;justify-content:space-between;align-items:center}
.vbar-tl-title{font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase;color:var(--muted)}
#vbar-time-display{font-size:11px;color:var(--blue);font-family:'Courier New',monospace}
#tl-canvas{display:block;width:100%;cursor:crosshair;border-radius:4px;flex-shrink:0}
.tl-legend{display:flex;gap:10px;flex-wrap:wrap;margin-top:2px}
.tl-leg{display:flex;align-items:center;gap:4px;font-size:10px;color:var(--muted)}
.tl-dot{width:8px;height:8px;border-radius:2px;flex-shrink:0}
.vbar-hints{font-size:10px;color:var(--muted);display:flex;gap:8px;flex-wrap:wrap;margin-top:4px}

.vbar-info{border-left:1px solid var(--border);padding:10px 14px;
  display:flex;flex-direction:column;gap:8px;overflow:hidden}
.vi-title{font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase;color:var(--muted)}
#vi-status{font-size:15px;font-weight:800;color:var(--dim)}
.vi-grid{display:grid;grid-template-columns:1fr 1fr;gap:4px 12px}
.vi-row{display:flex;flex-direction:column}
.vi-lbl{font-size:10px;color:var(--muted)}
.vi-val{font-size:12px;font-weight:700;color:var(--text);font-family:'Courier New',monospace}

#live-badge{display:none;background:var(--red);color:#fff;font-size:9px;font-weight:700;
  letter-spacing:1px;padding:2px 6px;border-radius:6px;
  animation:livepulse 1.4s ease-in-out infinite}
@keyframes livepulse{0%,100%{opacity:1}50%{opacity:.4}}

.foot-bar{display:none}
"""


# ─────────────────────────────────────────────────────────────────────────────
# JavaScript
# ─────────────────────────────────────────────────────────────────────────────
_JS = r"""
(function(){'use strict';
// ── polyfill ──────────────────────────────────────────────────────────────
if(!CanvasRenderingContext2D.prototype.roundRect){
  CanvasRenderingContext2D.prototype.roundRect=function(x,y,w,h,r){
    r=Math.min(r,w/2,h/2);this.beginPath();this.moveTo(x+r,y);
    this.arcTo(x+w,y,x+w,y+h,r);this.arcTo(x+w,y+h,x,y+h,r);
    this.arcTo(x,y+h,x,y,r);this.arcTo(x,y,x+w,y,r);this.closePath();
  };
}
// ── data ──────────────────────────────────────────────────────────────────
var CYCLES=__CYCLES__;
var IMU_T=__IMU_T__;
var IMU_MAG=__IMU_MAG__;
var T_END=__T_END__;
var V_OFF=__V_OFF__;
var SRC_R='__SRC_R__';
var SRC_L='__SRC_L__';
var CAM_MODE='__CAM_MODE__';
var MAX_MAG=Math.max.apply(null,IMU_MAG)*1.05||1;
// ── state ─────────────────────────────────────────────────────────────────
var imuNow=0, usingRight=CAM_MODE!=='left';
var video=document.getElementById('mpv');
var badge=document.getElementById('live-badge');
var liveDot=document.getElementById('live-dot');
// ── utils ─────────────────────────────────────────────────────────────────
function imuToVid(t){return Math.max(0,t+V_OFF);}
function vidToImu(t){return t-V_OFF;}
function fmt(s){s=Math.max(0,s);var m=Math.floor(s/60),sec=Math.floor(s%60);return m+':'+(sec<10?'0':'')+sec;}
function el(id){return document.getElementById(id);}
function setText(id,v){var e=el(id);if(e)e.textContent=v;}
function setColor(id,v){var e=el(id);if(e)e.style.color=v;}
function findCurrent(){
  for(var i=0;i<CYCLES.length;i++){var c=CYCLES[i];if(imuNow>=c.s0&&imuNow<=c.s1)return c;}
  return null;
}
// ── TIMELINE CANVAS (video bar) ───────────────────────────────────────────
var tlCanvas=el('tl-canvas');
var tlCtx=tlCanvas?tlCanvas.getContext('2d'):null;
var C={vp:'#10b981',vf:'#f59e0b',inv:'#ef4444',dead:'#374151',
       scrub:'#60a5fa',bg:'#111827',row:'#1a2234',txt:'#64748b'};

function resizeTl(){
  if(!tlCanvas||!tlCanvas.parentElement)return;
  var dpr=window.devicePixelRatio||1;
  var w=tlCanvas.parentElement.clientWidth;
  tlCanvas.width=Math.round(w*dpr);
  tlCanvas.height=Math.round(56*dpr);
  tlCanvas.style.width=w+'px';
  tlCanvas.style.height='56px';
  tlCtx.scale(dpr,dpr);
  drawTl();
}
function drawTl(){
  if(!tlCtx)return;
  var W=parseInt(tlCanvas.style.width)||100;
  var H=56,PAD=28,IW=W-PAD*2;
  tlCtx.clearRect(0,0,W,H);
  tlCtx.fillStyle=C.bg;tlCtx.fillRect(0,0,W,H);
  function tx(t){return PAD+(t/T_END)*IW;}

  // row labels
  tlCtx.fillStyle=C.txt;tlCtx.font='8px system-ui';tlCtx.textAlign='right';
  tlCtx.fillText('Ciclos',PAD-2,16+8);
  tlCtx.fillText('Prog.',PAD-2,32+6);

  // background rows
  tlCtx.fillStyle='#1a2234';tlCtx.fillRect(PAD,10,IW,18);
  tlCtx.fillStyle=C.dead;tlCtx.fillRect(PAD,30,IW,8);

  // cycles
  for(var i=0;i<CYCLES.length;i++){
    var c=CYCLES[i];
    var x0=tx(c.s0),x1=tx(c.s1),w=Math.max(2,x1-x0);
    var active=imuNow>=c.s0&&imuNow<=c.s1;
    tlCtx.fillStyle=c.vp?C.vp:c.vf?C.vf:C.inv;
    tlCtx.globalAlpha=active?1:.72;
    if(active){tlCtx.shadowBlur=8;tlCtx.shadowColor=C.scrub;}
    tlCtx.fillRect(x0,10,w,18);
    tlCtx.shadowBlur=0;tlCtx.globalAlpha=1;
    // progress
    if(c.s1<=imuNow){tlCtx.fillStyle=c.vp?C.vp:c.vf?C.vf:C.inv;tlCtx.fillRect(x0,30,w,8);}
    else if(c.s0<imuNow){tlCtx.fillStyle=c.vp?C.vp:c.vf?C.vf:C.inv;tlCtx.fillRect(x0,30,tx(imuNow)-x0,8);}
  }
  // scrubber
  var sx=tx(imuNow);
  tlCtx.save();tlCtx.strokeStyle=C.scrub;tlCtx.lineWidth=2;
  tlCtx.setLineDash([3,2]);
  tlCtx.beginPath();tlCtx.moveTo(sx,4);tlCtx.lineTo(sx,H-10);tlCtx.stroke();
  tlCtx.restore();
  // time bubble
  tlCtx.fillStyle=C.scrub;tlCtx.textAlign=sx>W/2?'right':'left';
  tlCtx.font='bold 8px system-ui';
  tlCtx.fillText(fmt(imuNow),sx+(sx>W/2?-3:3),8);
  // time axis
  tlCtx.fillStyle=C.txt;tlCtx.textAlign='center';tlCtx.font='8px system-ui';
  var steps=Math.min(8,Math.floor(T_END/60)+1);
  for(var j=0;j<=steps;j++){
    tlCtx.fillText(fmt((T_END/steps)*j),tx((T_END/steps)*j),H-1);
  }
}

// ── IMU FULL CHART ───────────────────────────────────────────────────────
var imuFull=el('imu-canvas-full'),imuFullCtx=imuFull?imuFull.getContext('2d'):null;
var imuZoom=el('imu-canvas-zoom'),imuZoomCtx=imuZoom?imuZoom.getContext('2d'):null;
var ZOOM_WIN=60; // seconds either side

function resizeImuCharts(){
  function setCanvas(canvas,h){
    if(!canvas||!canvas.parentElement)return;
    var dpr=window.devicePixelRatio||1,w=canvas.parentElement.clientWidth;
    canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
    canvas.style.width=w+'px';canvas.style.height=h+'px';
    canvas.getContext('2d').scale(dpr,dpr);
  }
  setCanvas(imuFull,100);
  setCanvas(imuZoom,100);
  drawImuFull();drawImuZoom();
}

function drawImuChart(ctx,canvas,tMin,tMax,label){
  if(!ctx)return;
  var W=parseInt(canvas.style.width)||100,H=parseInt(canvas.style.height)||100;
  var PAD_L=40,PAD_R=10,PAD_T=8,PAD_B=18;
  var IW=W-PAD_L-PAD_R,IH=H-PAD_T-PAD_B;
  ctx.clearRect(0,0,W,H);
  ctx.fillStyle=C.bg;ctx.fillRect(0,0,W,H);
  function tx(t){return PAD_L+(t-tMin)/(tMax-tMin)*IW;}
  function ty(m){return PAD_T+IH-(m/MAX_MAG)*IH;}

  // cycle regions
  for(var i=0;i<CYCLES.length;i++){
    var c=CYCLES[i];
    if(c.s1<tMin||c.s0>tMax)continue;
    var x0=tx(Math.max(c.s0,tMin)),x1=tx(Math.min(c.s1,tMax));
    ctx.fillStyle=c.vp?'rgba(16,185,129,.15)':c.vf?'rgba(245,158,11,.12)':'rgba(239,68,68,.1)';
    ctx.fillRect(x0,PAD_T,x1-x0,IH);
  }

  // IMU signal
  ctx.beginPath();ctx.strokeStyle='#3b82f6';ctx.lineWidth=1.5;
  var first=true;
  for(var j=0;j<IMU_T.length;j++){
    var t=IMU_T[j];
    if(t<tMin||t>tMax)continue;
    var x=tx(t),y=ty(IMU_MAG[j]);
    if(first){ctx.moveTo(x,y);first=false;}else ctx.lineTo(x,y);
  }
  ctx.stroke();

  // scrubber
  if(imuNow>=tMin&&imuNow<=tMax){
    var sx=tx(imuNow);
    ctx.save();ctx.strokeStyle=C.scrub;ctx.lineWidth=2;ctx.setLineDash([4,2]);
    ctx.beginPath();ctx.moveTo(sx,PAD_T);ctx.lineTo(sx,PAD_T+IH);ctx.stroke();ctx.restore();
  }

  // Y axis label
  ctx.fillStyle=C.txt;ctx.font='9px system-ui';ctx.textAlign='right';
  ctx.fillText(MAX_MAG.toFixed(0),PAD_L-2,PAD_T+8);
  ctx.fillText('0',PAD_L-2,PAD_T+IH);

  // X axis
  ctx.fillStyle=C.txt;ctx.font='8px system-ui';ctx.textAlign='center';
  var xt_steps=5;
  for(var k=0;k<=xt_steps;k++){
    var xt=tMin+(tMax-tMin)/xt_steps*k;
    ctx.fillText(fmt(xt),tx(xt),PAD_T+IH+12);
  }

  // label
  if(label){
    ctx.fillStyle='rgba(96,165,250,.8)';ctx.font='bold 10px system-ui';ctx.textAlign='left';
    ctx.fillText(label,PAD_L+4,PAD_T+13);
  }
}

function drawImuFull(){drawImuChart(imuFullCtx,imuFull,0,T_END,'Señal IMU completa — m/s²');}
function drawImuZoom(){
  var w2=ZOOM_WIN;
  var tMin=Math.max(0,imuNow-w2),tMax=Math.min(T_END,imuNow+w2);
  if(tMax-tMin<10){tMin=0;tMax=Math.min(T_END,20);}
  drawImuChart(imuZoomCtx,imuZoom,tMin,tMax,'Vista ampliada ±'+w2+'s');
}

// ── LIVE COUNTERS (Dashboard) ─────────────────────────────────────────────
function updateCounters(){
  var done=0,vdone=0,imudone=0;
  for(var i=0;i<CYCLES.length;i++){
    var c=CYCLES[i];
    if(c.s1<=imuNow){done++;if(c.vp)vdone++;if(c.iv)imudone++;}
  }
  var eff=done>0?Math.round(vdone/done*100):0;
  var cicHr=vdone>0&&imuNow>5?Math.round(vdone*(3600/imuNow)):0;
  var tonHr=cicHr*60;
  setText('lk-done',done);
  setText('lk-valid',vdone+' ('+eff+'%)');
  setText('lk-ciclhr',cicHr);
  setText('lk-tonhr','~'+tonHr);
  setText('lk-imutime',fmt(imuNow));
}

// ── VIDEO BAR PANEL ───────────────────────────────────────────────────────
function updateVBar(){
  var c=findCurrent();
  setText('vbar-time-display','IMU '+fmt(imuNow)+' | Video '+fmt(video.currentTime));
  if(c){
    var pct=Math.round((imuNow-c.s0)/(c.s1-c.s0)*100);
    var st=c.vp?'✓ Carga válida':c.vf?'◎ Movimiento':'✗ Sin camión';
    var sc=c.vp?C.vp:c.vf?C.vf:C.inv;
    setText('vi-status',st);setColor('vi-status',sc);
    setText('vi-cycle','#'+(c.id||'?')+' ('+pct+'%)');
    setText('vi-dur',c.dur.toFixed(1)+'s');
    setText('vi-hmm',c.hmm||'—');
    setText('vi-conf',c.conf?c.conf.toFixed(2):'—');
  } else {
    setText('vi-status','⏸ Tiempo muerto');setColor('vi-status',C.txt);
    setText('vi-cycle','—');setText('vi-dur','—');setText('vi-hmm','—');setText('vi-conf','—');
  }
}

// ── TABLE HIGHLIGHT ───────────────────────────────────────────────────────
function highlightRow(){
  var c=findCurrent();
  document.querySelectorAll('.cycle-row').forEach(function(r){r.classList.remove('row-active');});
  if(c){
    var row=document.querySelector('.cycle-row[data-id="'+c.id+'"]');
    if(row)row.classList.add('row-active');
  }
}

// ── CYCLE DETAIL (Señal en Vivo) ──────────────────────────────────────────
function updateCycleDetail(){
  var c=findCurrent();
  if(c){
    var st=c.vp?'✓ Carga válida':c.vf?'◎ Movimiento':'✗ Sin camión';
    var sc=c.vp?C.vp:c.vf?C.vf:C.inv;
    setText('cy-status-big',st);setColor('cy-status-big',sc);
    setText('cy-id','#'+(c.id||'?'));
    setText('cy-s0',c.s0.toFixed(1)+'s');setText('cy-s1',c.s1.toFixed(1)+'s');
    setText('cy-dur',c.dur.toFixed(2)+'s');
    setText('cy-hmm',c.hmm||'—');setText('cy-conf',c.conf?c.conf.toFixed(3):'—');
  } else {
    setText('cy-status-big','⏸ Tiempo muerto');setColor('cy-status-big',C.txt);
    setText('cy-id','—');setText('cy-s0','—');setText('cy-s1','—');
    setText('cy-dur','—');setText('cy-hmm','—');setText('cy-conf','—');
  }
}

// ── TICK (called on timeupdate) ────────────────────────────────────────────
function tick(){
  imuNow=vidToImu(video.currentTime);
  drawTl();
  updateVBar();
  updateCounters();
  highlightRow();
  // only draw IMU charts if panel is visible
  var livePanel=el('panel-live');
  if(livePanel&&livePanel.classList.contains('active')){
    drawImuFull();drawImuZoom();updateCycleDetail();
  }
}

// ── VIDEO EVENTS ──────────────────────────────────────────────────────────
if(video){
  video.addEventListener('timeupdate',tick);
  video.addEventListener('seeked',tick);
  video.addEventListener('play',function(){
    if(badge)badge.style.display='inline-block';
    if(liveDot)liveDot.style.display='inline-block';
  });
  video.addEventListener('pause',function(){
    if(badge)badge.style.display='none';
    if(liveDot)liveDot.style.display='none';
  });
  video.addEventListener('ended',function(){
    if(badge)badge.style.display='none';
    if(liveDot)liveDot.style.display='none';
  });
}

// ── TIMELINE CLICK ────────────────────────────────────────────────────────
if(tlCanvas){
  tlCanvas.addEventListener('click',function(e){
    var rect=tlCanvas.getBoundingClientRect(),rx=e.clientX-rect.left;
    var W=rect.width,PAD=28;
    var t=((rx-PAD)/(W-PAD*2))*T_END;
    if(video)video.currentTime=imuToVid(Math.max(0,Math.min(T_END,t)));
  });
}

// ── IMU CHART CLICK ───────────────────────────────────────────────────────
function addImuChartClick(canvas,tMin,tMax){
  if(!canvas)return;
  canvas.addEventListener('click',function(e){
    var rect=canvas.getBoundingClientRect(),rx=e.clientX-rect.left;
    var W=rect.width,PAD_L=40;
    var t=tMin+(rx-PAD_L)/(W-PAD_L-10)*(tMax-tMin);
    if(video)video.currentTime=imuToVid(Math.max(0,Math.min(T_END,t)));
  });
}
addImuChartClick(imuFull,0,T_END);

// ── SPEED BUTTONS ─────────────────────────────────────────────────────────
document.querySelectorAll('.spd-btn').forEach(function(b){
  b.addEventListener('click',function(){
    if(video)video.playbackRate=parseFloat(b.dataset.spd);
    document.querySelectorAll('.spd-btn').forEach(function(x){x.classList.remove('active');});
    b.classList.add('active');
  });
});

// ── CAMERA SWITCH ─────────────────────────────────────────────────────────
var camBtn=el('cam-btn');
if(camBtn&&video){
  camBtn.addEventListener('click',function(){
    var t=video.currentTime,playing=!video.paused;
    usingRight=!usingRight;
    video.src=usingRight?SRC_R:SRC_L;video.load();video.currentTime=t;
    if(playing)video.play().catch(function(){});
    camBtn.textContent='📷 '+(usingRight?'Ver Izq':'Ver Der');
  });
}

// ── TABLE ROW CLICK ───────────────────────────────────────────────────────
document.querySelectorAll('.cycle-row').forEach(function(row){
  row.addEventListener('click',function(){
    var s0=parseFloat(row.dataset.s0||'0');
    if(video){video.currentTime=imuToVid(s0);video.play().catch(function(){});}
    el('nav-ciclos')&&el('nav-ciclos').click();
  });
  row.title='Click → ir a este ciclo';
});

// ── KEYBOARD ─────────────────────────────────────────────────────────────
document.addEventListener('keydown',function(e){
  if(e.target.tagName==='INPUT'||e.target.tagName==='TEXTAREA')return;
  if(!video)return;
  if(e.code==='Space'){e.preventDefault();video.paused?video.play():video.pause();}
  if(e.code==='ArrowRight')video.currentTime+=5;
  if(e.code==='ArrowLeft')video.currentTime-=5;
  if(e.key==='n'||e.key==='N'){var nx=CYCLES.find(function(c){return c.s0>imuNow+.1;});if(nx)video.currentTime=imuToVid(nx.s0);}
  if(e.key==='p'||e.key==='P'){var pr=[].concat(CYCLES).reverse().find(function(c){return c.s0<imuNow-.5;});if(pr)video.currentTime=imuToVid(pr.s0);}
});

// ── NAVIGATION ────────────────────────────────────────────────────────────
function navigate(id){
  document.querySelectorAll('.panel').forEach(function(p){p.classList.remove('active');});
  document.querySelectorAll('.nav-item').forEach(function(n){n.classList.remove('active');});
  var p=el('panel-'+id);if(p)p.classList.add('active');
  var n=el('nav-'+id);if(n)n.classList.add('active');
  // if switching to live, draw IMU charts
  if(id==='live'){
    setTimeout(function(){resizeImuCharts();drawImuFull();drawImuZoom();updateCycleDetail();},30);
  }
}
document.querySelectorAll('.nav-item').forEach(function(item){
  item.addEventListener('click',function(){navigate(item.dataset.panel);});
});

// ── RESIZE ────────────────────────────────────────────────────────────────
var ro=typeof ResizeObserver!=='undefined'?new ResizeObserver(function(){
  resizeTl();
  var lp=el('panel-live');
  if(lp&&lp.classList.contains('active'))resizeImuCharts();
}):null;
if(ro&&tlCanvas&&tlCanvas.parentElement)ro.observe(tlCanvas.parentElement);
if(ro&&imuFull&&imuFull.parentElement)ro.observe(imuFull.parentElement);
if(!ro)window.addEventListener('resize',function(){resizeTl();resizeImuCharts();});

resizeTl();
if(imuFull&&el('panel-live')&&el('panel-live').classList.contains('active'))resizeImuCharts();
tick();

console.log('Mining Productivity 2.0 — '+CYCLES.length+' ciclos | Space N P ←→');
})();
"""


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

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
    imu_data = summary.get("imu_chart_data", {"t": [], "mag": []})

    # ── KPIs ──────────────────────────────────────────────────────────────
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

    score_color = "#10b981" if operator_score > 80 else "#f59e0b" if operator_score > 60 else "#ef4444"
    if "Cuello" in logistic_status:
        ls_color, ls_bg = "#ef4444", "rgba(239,68,68,0.12)"
    elif "Sobre" in logistic_status:
        ls_color, ls_bg = "#f59e0b", "rgba(245,158,11,0.12)"
    else:
        ls_color, ls_bg = "#10b981", "rgba(16,185,129,0.12)"

    prod_pct = max(0.0, min(100.0, 100.0 - idle_pct))
    timeline_min = f"{timeline_s / 60:.1f}" if timeline_s > 0 else "—"
    valid_pct_str = f"{100 * n_valid_p / n_total:.1f}%" if n_total > 0 else "—"

    # SVG score gauge
    r = 48
    circ = 2.0 * math.pi * r
    dash_off = circ * (1.0 - operator_score / 100.0)
    score_svg = (
        '<svg width="120" height="120" viewBox="0 0 120 120">'
        '<circle cx="60" cy="60" r="' + str(r) + '" fill="none" stroke="rgba(255,255,255,0.07)" stroke-width="9"/>'
        '<circle cx="60" cy="60" r="' + str(r) + '" fill="none" stroke="' + score_color + '" stroke-width="9"'
        ' stroke-dasharray="' + f"{circ:.2f}" + '" stroke-dashoffset="' + f"{dash_off:.2f}" + '"'
        ' stroke-linecap="round" transform="rotate(-90 60 60)"/>'
        '<text x="60" y="56" text-anchor="middle" fill="white" font-size="23" font-weight="800" font-family="system-ui,sans-serif">' + str(operator_score) + '</text>'
        '<text x="60" y="71" text-anchor="middle" fill="' + score_color + '" font-size="10" font-family="system-ui,sans-serif">' + _html_escape(operator_level) + '</text>'
        '<text x="60" y="83" text-anchor="middle" fill="rgba(255,255,255,0.3)" font-size="8" font-family="system-ui,sans-serif">/100</text>'
        '</svg>'
    )

    # Idle annotation
    if idle_pct > 30:
        idle_msg, idle_clr = "&#9650; Tiempo muerto elevado", "#ef4444"
    elif idle_pct < 5:
        idle_msg, idle_clr = "&#9660; Posible saturaci&oacute;n", "#f59e0b"
    else:
        idle_msg, idle_clr = "&#10003; Balance normal", "#10b981"

    recs = summary.get("operator_recommendations", [])
    alignment_method_e = _html_escape(str(kpi.get("alignment_method", kpi.get("alignment_mode", "—"))))
    camera_mode_e = _html_escape(camera_mode)
    imu_file_e = _html_escape(str(kpi.get("imu_input_file", "—")))

    recs_html = "".join("<li>" + _html_escape(str(r_)) + "</li>" for r_ in recs)
    alerts_html = _build_alerts_html(bi_alerts)

    # JS data
    cycles_json = _build_cycles_json(cycles)
    imu_t_json = json.dumps(imu_data.get("t", []), separators=(",", ":"))
    imu_mag_json = json.dumps(imu_data.get("mag", []), separators=(",", ":"))
    src_r = "../inputs/shovel_right.mp4"
    src_l = "../inputs/shovel_left.mp4"
    primary_src = src_l if camera_mode == "left" else src_r
    cam_btn_label = "Ver Izq" if camera_mode != "left" else "Ver Der"

    # Build JS
    js_block = _build_js(cycles_json, imu_t_json, imu_mag_json,
                         timeline_s, imu_offset, src_r, src_l, camera_mode)

    html = (
        "<!doctype html>\n<html lang=\"es\">\n<head>\n"
        "<meta charset=\"utf-8\"/>\n"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"/>\n"
        "<title>Mining Productivity 2.0 — Hitachi EX-5600</title>\n"
        "<style>" + _CSS + "</style>\n"
        "</head>\n<body>\n"
        # Header
        + _s_header(timeline_min, n_valid_p, n_total)
        # Sidebar
        + _s_sidebar()
        # Main panels
        + '<div class="main">\n'
        + _panel_dashboard(score_svg, score_color, productive_min, idle_min, prod_pct,
                           idle_msg, idle_clr, n_valid_p, n_total, valid_pct_str,
                           pred_cycles_hr, pred_tons_hr, mean_combined,
                           logistic_status, logistic_action, ls_color, ls_bg,
                           idle_pct, bi_alerts, alerts_html)
        + _panel_live()
        + _panel_charts(_build_charts_premium(charts_data))
        + _panel_cycles(_build_rows_html(cycles), len(cycles))
        + _panel_tech(kpi, recs_html, alignment_method_e, corr_peak, imu_offset,
                      camera_mode_e, imu_file_e)
        + '</div>\n'
        # Video bar
        + _s_vbar(primary_src, cam_btn_label)
        + js_block
        + "\n</body>\n</html>"
    )
    path.write_text(html, encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Section builders
# ─────────────────────────────────────────────────────────────────────────────

def _s_header(timeline_min: str, n_valid_p: int, n_total: int) -> str:
    valid_pct = f"{100 * n_valid_p / n_total:.0f}%" if n_total > 0 else "—"
    return (
        '<header class="hdr">'
        '<div class="hdr-brand">'
        '<div><div class="hdr-logo">MINING PRODUCTIVITY <span class="acc">2.0</span></div>'
        '<div class="hdr-sub">Pala Hitachi EX-5600 &middot; Jebi Hackathon 2026 &middot; Grupo 03</div></div>'
        '</div>'
        '<div class="hdr-pills">'
        '<span id="live-dot"></span>'
        '<span class="pill">IMU + YOLOv8 + HMM</span>'
        '<span class="pill pill-g">&#9679;&nbsp;Reporte Final</span>'
        '<span class="pill pill-b">Sesi&oacute;n ' + _html_escape(timeline_min) + ' min</span>'
        '<span class="pill">Cargas ' + str(n_valid_p) + '/' + str(n_total) + ' (' + valid_pct + ')</span>'
        '</div>'
        '</header>'
    )


def _s_sidebar() -> str:
    def _item(panel_id: str, icon: str, label: str) -> str:
        active = ' active' if panel_id == 'dashboard' else ''
        return (
            '<div class="nav-item' + active + '" data-panel="' + panel_id + '" id="nav-' + panel_id + '">'
            '<span class="nav-icon">' + icon + '</span>' + label + '</div>'
        )
    return (
        '<nav class="sidebar">'
        '<div class="nav-section">Vistas</div>'
        + _item('dashboard', '📊', 'Dashboard')
        + _item('live', '⚡', 'Se&ntilde;al en Vivo')
        + _item('charts', '📈', 'An&aacute;lisis')
        + '<div class="nav-sep"></div>'
        '<div class="nav-section">Datos</div>'
        + _item('ciclos', '🔄', 'Ciclos')
        + _item('tech', '⚙', 'T&eacute;cnico')
        + '</nav>'
    )


def _panel_dashboard(
    score_svg: str, score_color: str,
    productive_min: float, idle_min: float, prod_pct: float,
    idle_msg: str, idle_clr: str,
    n_valid_p: int, n_total: int, valid_pct_str: str,
    pred_cycles_hr: int, pred_tons_hr: int, mean_combined: float,
    logistic_status: str, logistic_action_e: str, ls_color: str, ls_bg: str,
    idle_pct: float, bi_alerts: list, alerts_html: str,
) -> str:
    alert_count = len(bi_alerts)
    badge_cls = "al-badge-red" if alert_count > 0 else "al-badge-green"
    badge_txt = str(alert_count) + (" alertas" if alert_count != 1 else " alerta")
    return (
        '<div class="panel active" id="panel-dashboard">'
        '<div class="sec-lbl">Performance del Operador</div>'
        '<div class="hero">'
        '<div class="score-card"><div class="c-lbl">Operator Score</div>' + score_svg + '</div>'
        '<div class="card">'
        '<div class="stripe" style="background:linear-gradient(90deg,#10b981,#059669)"></div>'
        '<div class="c-lbl">Tiempo Productivo vs Muerto</div>'
        '<div class="t-row"><div><span class="t-prod">' + f"{productive_min:.1f}" + '</span><span class="t-lbl">min activo</span></div>'
        '<div><span class="t-idle">' + f"{idle_min:.1f}" + '</span><span class="t-lbl">min muerto</span></div></div>'
        '<div class="t-bar"><div class="t-fill" style="width:' + f"{prod_pct:.1f}" + '%"></div></div>'
        '<div class="c-sub" style="color:' + idle_clr + ';font-weight:600">' + idle_msg + '</div>'
        '</div>'
        '<div class="card">'
        '<div class="stripe" style="background:linear-gradient(90deg,#3b82f6,#2563eb)"></div>'
        '<div class="c-lbl">Ciclos con Cami&oacute;n Validado</div>'
        '<div class="c-val">' + str(n_valid_p) + '<span class="c-unit">/ ' + str(n_total) + '</span></div>'
        '<div class="c-sub">Precisi&oacute;n: <strong style="color:#3b82f6">' + valid_pct_str + '</strong>'
        ' &nbsp;&bull;&nbsp; Score: <strong style="color:#8b5cf6">' + f"{mean_combined:.2f}" + '</strong></div>'
        '</div>'
        '<div class="card">'
        '<div class="stripe" style="background:linear-gradient(90deg,#8b5cf6,#7c3aed)"></div>'
        '<div class="c-lbl">Proyecci&oacute;n 1 Hora</div>'
        '<div class="pred-rows">'
        '<div><span class="pred-val">' + str(pred_cycles_hr) + '</span><span class="pred-unit"> ciclos/hr</span></div>'
        '<div><span class="pred-val" style="color:#8b5cf6">~' + str(pred_tons_hr) + '</span><span class="pred-unit"> ton/hr</span></div>'
        '</div>'
        '<div class="pred-note">* Extrapolaci&oacute;n lineal · 60 ton/cuch. EX-5600</div>'
        '</div>'
        '</div>'
        # Live counter cards
        '<div class="sec-lbl" style="margin-top:14px">Contadores en Vivo</div>'
        '<div class="live-kpi-grid">'
        '<div class="lk-card"><div class="lk-label">Tiempo IMU</div><div class="lk-val" id="lk-imutime">0:00</div><div class="lk-sub">posici&oacute;n actual</div></div>'
        '<div class="lk-card"><div class="lk-label">Ciclos Completados</div><div class="lk-val" id="lk-done">0</div><div class="lk-sub">hasta este momento</div></div>'
        '<div class="lk-card"><div class="lk-label">Cargas V&aacute;lidas</div><div class="lk-val" id="lk-valid">0</div><div class="lk-sub">con cami&oacute;n confirmado</div></div>'
        '<div class="lk-card"><div class="lk-label">Ciclos/Hora (est.)</div><div class="lk-val" id="lk-ciclhr">0</div><div class="lk-sub">a ritmo actual</div></div>'
        '<div class="lk-card"><div class="lk-label">Ton/Hora (est.)</div><div class="lk-val" id="lk-tonhr">~0</div><div class="lk-sub">60 ton · EX-5600</div></div>'
        '</div>'
        # Ops
        '<div class="sec-lbl" style="margin-top:14px">Estado Operativo</div>'
        '<div class="ops">'
        '<div class="card"><div class="c-lbl">Log&iacute;stica de Flota</div>'
        '<div class="ls-badge" style="background:' + ls_bg + ';border-color:' + ls_color + ';color:' + ls_color + '">&#11044;&nbsp;' + _html_escape(logistic_status) + '</div>'
        '<div class="ls-action" style="border-left-color:' + ls_color + '">' + logistic_action_e + '</div>'
        '<div class="ls-stats">'
        '<div><span class="ls-stat-lbl">Tiempo muerto</span><strong class="ls-stat-val">' + f"{idle_pct:.1f}" + '%</strong></div>'
        '<div><span class="ls-stat-lbl">Ciclos IMU</span><strong class="ls-stat-val">' + str(n_total) + '</strong></div>'
        '<div><span class="ls-stat-lbl">Cargas</span><strong class="ls-stat-val">' + str(n_valid_p) + '</strong></div>'
        '</div></div>'
        '<div class="card">'
        '<div class="al-hdr"><div class="c-lbl" style="margin:0">Alertas <small style="font-size:9px;color:var(--muted)">(copiloto)</small></div>'
        '<span class="al-badge ' + badge_cls + '">' + badge_txt + '</span></div>'
        '<div class="al-scroll">' + alerts_html + '</div>'
        '</div></div>'
        '</div>'
    )


def _panel_live() -> str:
    return (
        '<div class="panel" id="panel-live">'
        '<div class="sec-lbl">Se&ntilde;al IMU &mdash; sincronizada con el video</div>'
        '<div class="two-col">'
        '<div>'
        '<div class="imu-chart-wrap">'
        '<h3>Vista completa &mdash; click para navegar</h3>'
        '<canvas id="imu-canvas-full" height="100"></canvas>'
        '</div>'
        '<div class="imu-chart-wrap">'
        '<h3>Vista ampliada &plusmn;60s alrededor del cursor</h3>'
        '<canvas id="imu-canvas-zoom" height="100"></canvas>'
        '</div>'
        '<div class="imu-legend">'
        '<div class="imu-leg"><div class="imu-dot" style="background:#3b82f6"></div>Magnitud acc. IMU</div>'
        '<div class="imu-leg"><div class="imu-dot" style="background:#10b981"></div>Carga v&aacute;lida</div>'
        '<div class="imu-leg"><div class="imu-dot" style="background:#f59e0b"></div>Movimiento</div>'
        '<div class="imu-leg"><div class="imu-dot" style="background:#ef4444"></div>Sin cami&oacute;n</div>'
        '</div>'
        '</div>'
        '<div class="cy-detail">'
        '<div class="cy-detail-title">Ciclo en Curso</div>'
        '<div id="cy-status-big">&#9646; Inactivo</div>'
        '<div class="cy-row"><span class="cy-lbl">Ciclo ID</span><span id="cy-id" class="cy-val">—</span></div>'
        '<div class="cy-row"><span class="cy-lbl">Inicio IMU</span><span id="cy-s0" class="cy-val">—</span></div>'
        '<div class="cy-row"><span class="cy-lbl">Fin IMU</span><span id="cy-s1" class="cy-val">—</span></div>'
        '<div class="cy-row"><span class="cy-lbl">Duraci&oacute;n</span><span id="cy-dur" class="cy-val">—</span></div>'
        '<div class="cy-row"><span class="cy-lbl">Estado HMM</span><span id="cy-hmm" class="cy-val">—</span></div>'
        '<div class="cy-row"><span class="cy-lbl">Conf. IMU</span><span id="cy-conf" class="cy-val">—</span></div>'
        '</div>'
        '</div>'
        '</div>'
    )


def _panel_charts(charts_html: str) -> str:
    return (
        '<div class="panel" id="panel-charts">'
        '<div class="sec-lbl">An&aacute;lisis T&eacute;cnico</div>'
        '<div class="cg">' + charts_html + '</div>'
        '</div>'
    )


def _panel_cycles(rows_html: str, total: int) -> str:
    shown = min(total, 200)
    caption = f"{shown} de {total} ciclos" if total > 200 else f"{total} ciclos"
    return (
        '<div class="panel" id="panel-ciclos">'
        '<div class="sec-lbl">Ciclos Detectados &mdash; ' + caption + ' (click fila &rarr; saltar video)</div>'
        '<div class="tbl-wrap"><table>'
        '<thead><tr>'
        '<th>ID</th><th>Inicio</th><th>Fin</th><th>Dur.</th>'
        '<th>V&aacute;lido</th><th>Prec.</th><th>IMU</th><th>HMM</th>'
        '<th>Conf.</th><th>Score</th><th>Cam. D</th><th>t video</th>'
        '</tr></thead>'
        '<tbody>' + rows_html + '</tbody>'
        '</table></div>'
        '</div>'
    )


def _panel_tech(
    kpi: dict, recs_html: str, alignment_method_e: str,
    corr_peak: float, imu_offset: float, camera_mode_e: str, imu_file_e: str,
) -> str:
    def _item(label: str, val: str) -> str:
        return (
            '<div class="tk-item"><div class="tk-lbl">' + label + '</div>'
            '<div class="tk-val">' + val + '</div></div>'
        )
    tech = (
        _item("Archivo IMU", imu_file_e)
        + _item("M&eacute;todo alineaci&oacute;n", alignment_method_e)
        + _item("Offset IMU&rarr;video", f"{imu_offset:+.4f} s")
        + _item("Corr. alineaci&oacute;n", f"{corr_peak:.4f}")
        + _item("C&aacute;mara activa", camera_mode_e)
        + _item("Ciclos IMU totales", str(kpi.get("cycles_total", "—")))
        + _item("Ciclos IMU v&aacute;lidos", str(kpi.get("imu_valid_cycles", "—")))
        + _item("Anomal&iacute;as IMU", str(kpi.get("anomaly_cycles", "—")))
        + _item("Score comb. medio", str(round(float(kpi.get("mean_combined_score", 0)), 3)))
        + _item("Conf. IMU media", str(round(float(kpi.get("mean_imu_confidence", 0)), 3)))
        + _item("Timeline total", str(round(float(kpi.get("timeline_span_s", 0)))) + " s")
        + _item("Muestras IMU", str(kpi.get("imu_samples", "—")))
        + _item("Filtro dur.", str(kpi.get("min_segment_s", "")) + "–" + str(kpi.get("max_segment_s", "")) + " s")
        + _item("Seg. descartados", str(kpi.get("segments_dropped_by_duration", "—")))
        + _item("Windowed method", _html_escape(str(kpi.get("windowed_method", "—"))))
        + _item("Windowed corr.", str(round(float(kpi.get("windowed_correlation_mean", 0)), 4)))
    )
    return (
        '<div class="panel" id="panel-tech">'
        '<div class="sec-lbl">Par&aacute;metros T&eacute;cnicos</div>'
        '<div class="tk-grid">' + tech + '</div>'
        '<div class="sec-lbl" style="margin-top:16px">Recomendaciones del Sistema</div>'
        '<ul class="recs">' + recs_html + '</ul>'
        '</div>'
    )


def _build_charts_premium(charts_data: dict) -> str:
    if not charts_data:
        return '<div class="no-charts">Gr&aacute;ficos no disponibles (matplotlib no instalado).</div>'
    wide = {"imu_timeline", "timeline_gantt", "sync_chart", "alignment_comparison"}
    order = ["imu_timeline", "imu_scores", "duration_hist", "timeline_gantt",
             "validation_bars", "sync_chart", "alignment_comparison"]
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
            + note_html + '</div>'
        )
    return "".join(parts) or '<div class="no-charts">Sin gr&aacute;ficos generados.</div>'


def _s_vbar(primary_src: str, cam_btn_label: str) -> str:
    return (
        '<div class="vbar">'
        # Video player
        '<div class="vbar-video">'
        '<video id="mpv" controls playsinline preload="metadata">'
        '<source src="' + _html_escape(primary_src) + '" type="video/mp4">'
        '</video>'
        '<div class="vbar-vid-controls">'
        '<span id="live-badge">&#9679; LIVE</span>'
        '<button class="vbar-btn spd-btn" data-spd="0.25">0.25x</button>'
        '<button class="vbar-btn spd-btn" data-spd="0.5">0.5x</button>'
        '<button class="vbar-btn spd-btn active" data-spd="1">1x</button>'
        '<button class="vbar-btn spd-btn" data-spd="2">2x</button>'
        '<button class="vbar-btn spd-btn" data-spd="4">4x</button>'
        '<button class="vbar-btn" id="cam-btn">&#128247; ' + _html_escape(cam_btn_label) + '</button>'
        '</div>'
        '</div>'
        # Timeline
        '<div class="vbar-timeline">'
        '<div class="vbar-tl-header">'
        '<span class="vbar-tl-title">Timeline &mdash; click para navegar</span>'
        '<span id="vbar-time-display" style="font-size:11px;color:var(--blue);font-family:monospace">0:00</span>'
        '</div>'
        '<div style="flex:1;min-height:0"><canvas id="tl-canvas"></canvas></div>'
        '<div class="tl-legend">'
        '<div class="tl-leg"><div class="tl-dot" style="background:#10b981"></div>Carga v&aacute;lida</div>'
        '<div class="tl-leg"><div class="tl-dot" style="background:#f59e0b"></div>Movimiento</div>'
        '<div class="tl-leg"><div class="tl-dot" style="background:#ef4444"></div>Sin cami&oacute;n</div>'
        '<div class="tl-leg"><div class="tl-dot" style="background:#374151"></div>Muerto</div>'
        '</div>'
        '<div class="vbar-hints"><kbd>Space</kbd> Play/Pause &nbsp;<kbd>N</kbd> Sig. &nbsp;<kbd>P</kbd> Ant. &nbsp;<kbd>&#8592;&#8594;</kbd> &plusmn;5s</div>'
        '</div>'
        # Info
        '<div class="vbar-info">'
        '<div class="vi-title">Ciclo Activo</div>'
        '<div id="vi-status">&#9646; Inactivo</div>'
        '<div class="vi-grid">'
        '<div class="vi-row"><span class="vi-lbl">Ciclo</span><span id="vi-cycle" class="vi-val">—</span></div>'
        '<div class="vi-row"><span class="vi-lbl">Dur.</span><span id="vi-dur" class="vi-val">—</span></div>'
        '<div class="vi-row"><span class="vi-lbl">HMM</span><span id="vi-hmm" class="vi-val">—</span></div>'
        '<div class="vi-row"><span class="vi-lbl">Conf.</span><span id="vi-conf" class="vi-val">—</span></div>'
        '</div>'
        '</div>'
        '</div>'
    )


# ─────────────────────────────────────────────────────────────────────────────
# Row builder
# ─────────────────────────────────────────────────────────────────────────────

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
            '<tr class="cycle-row" data-id="' + _html_escape(cid) + '" data-s0="' + str(s0) + '">'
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


# ─────────────────────────────────────────────────────────────────────────────
# JS / JSON helpers
# ─────────────────────────────────────────────────────────────────────────────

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
            "iv": bool(c.get("imu_valid_cycle")),
            "hmm": str(c.get("hmm_state_name", "")),
            "conf": round(float(c.get("imu_confidence", 0)), 3),
        })
    return json.dumps(slim, separators=(",", ":"), ensure_ascii=False)


def _build_js(
    cycles_json: str,
    imu_t_json: str,
    imu_mag_json: str,
    timeline_end: float,
    imu_offset: float,
    src_r: str,
    src_l: str,
    camera_mode: str,
) -> str:
    js = _JS
    js = js.replace("__CYCLES__", cycles_json)
    js = js.replace("__IMU_T__", imu_t_json)
    js = js.replace("__IMU_MAG__", imu_mag_json)
    js = js.replace("__T_END__", str(round(timeline_end, 3)))
    js = js.replace("__V_OFF__", str(round(imu_offset, 4)))
    js = js.replace("__SRC_R__", src_r)
    js = js.replace("__SRC_L__", src_l)
    js = js.replace("__CAM_MODE__", camera_mode)
    return "<script>" + js + "</script>"


# ─────────────────────────────────────────────────────────────────────────────
# Utils
# ─────────────────────────────────────────────────────────────────────────────

def _build_alerts_html(bi_alerts: list[dict]) -> str:
    if not bi_alerts:
        return (
            '<div class="no-alerts">'
            '<div style="font-size:24px;margin-bottom:5px">&#10003;</div>'
            "No se detectaron anomal&iacute;as."
            "</div>"
        )
    parts = []
    for a in bi_alerts:
        cls = "al-high" if a.get("severity") == "high" else "al-med"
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


def _html_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _build_kpi_html(kpi: dict) -> str:
    """Kept for backwards compatibility."""
    return ""
