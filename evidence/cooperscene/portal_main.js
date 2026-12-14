import{e as u,a as g,c as f}from"./branding-Dp5zFtxj.js";import{c as i,r as p,f as w}from"./downloadCounter-5zgQresf.js";const h=["mini-set","full-dataset","mcap"];function v(e){return e==="mini"?"mini-set":e==="mcap"?"mcap":"full-dataset"}const t={scenes:[],downloads:[],loading:!0};async function d(){console.log(`Multi-vehicle Sensing Data landing page initializing in ${u} mode...`),g(f),await l(),m(),y(),console.log("Multi-vehicle Sensing Data landing page initialized successfully")}async function l(){try{const e=await fetch("./config.json");if(!e.ok)throw new Error(`Failed to load config: ${e.status}`);const n=await e.json();t.scenes=n.rrdFiles||[],t.downloads=n.downloads||[],t.loading=!1,console.log(`Loaded ${t.scenes.length} scenes from config.json`)}catch(e){console.error("Error loading scene configuration:",e),$("Failed to load scene configuration. Please try again later."),t.loading=!1}}function y(){const e=document.getElementById("downloads-section"),n=document.getElementById("download-cards-grid");if(!(!e||!n||t.downloads.length===0)){for(const o of t.downloads){const s=document.createElement("div");s.className="download-card";const c=document.createElement("h3");c.className="download-card-title",c.textContent=o.title;const r=document.createElement("span");r.className="download-card-size",r.textContent=o.size,c.appendChild(r);const a=document.createElement("a");a.className="download-btn",a.href=o.url,a.textContent="Download",a.addEventListener("click",()=>i(v(o.id))),s.append(c,a),n.appendChild(s)}e.hidden=!1,p(document.querySelector("[data-download-total]"),h)}}function m(){const e=document.getElementById("scene-cards-grid");if(!e){console.error("Scene cards grid container not found");return}if(e.innerHTML="",t.scenes.length===0){e.innerHTML=`
      <div class="error-message" style="grid-column: 1/-1; text-align: center; padding: 3rem;">
        <p style="font-size: 1.5rem; color: var(--text-secondary);">No scenes available at this time.</p>
      </div>
    `;return}for(const n of t.scenes){const o=E(n);e.appendChild(o)}}function E(e){const n=document.createElement("div");n.className="scene-card",n.id=`card-${e.id}`;const o=w(e.title),s=`./viewer.html?scene=${e.id}`,c=e.thumbnail?`<img src="${e.thumbnail}" alt="${o} thumbnail" />`:"<span>Preview Image</span>",r=e.sceneZipUrl?`<a class="scene-btn scene-btn-download" href="${e.sceneZipUrl}" data-scene="${e.id}">Download</a>`:"";n.innerHTML=`
    <a class="scene-card-link" href="${s}">
      <div class="scene-card-thumbnail">
        ${c}
      </div>
    </a>
    <div class="scene-card-footer">
      <h3 class="scene-card-title">${o}</h3>
      <div class="scene-card-actions">
        <a class="scene-btn scene-btn-view" href="${s}">View</a>
        ${r}
      </div>
    </div>
  `;const a=n.querySelector(".scene-btn-download");return a&&a.addEventListener("click",()=>i("full-dataset")),n}function $(e){const n=document.getElementById("scene-cards-grid");n&&(n.innerHTML=`
      <div class="error-message" style="grid-column: 1/-1; text-align: center; padding: 3rem;">
        <p style="font-size: 1.5rem; color: var(--error-color); margin-bottom: 1rem;">â ï¸ Error</p>
        <p style="color: var(--text-secondary);">${e}</p>
      </div>
    `)}document.readyState==="loading"?document.addEventListener("DOMContentLoaded",d):d();window.cooperScenes={state:t,loadSceneConfig:l,renderSceneCards:m};
//# sourceMappingURL=main-DlOmMHBG.js.map

