// PulseSense front-end logic (no external deps)
(function(){
  const $ = (sel, root=document) => root.querySelector(sel);
  const $$ = (sel, root=document) => Array.from(root.querySelectorAll(sel));

  const startBtn = $('#startBtn');
  const riskForm = $('#riskForm');
  const predictBtn = $('#predictBtn');
  const loader = $('#loader');
  const results = $('#results');
  const gauge = $('.gauge');
  const gaugeText = $('#gaugeText');
  const progress = $('.gauge .progress');
  const confidenceEl = $('#confidence');
  const factorsEl = $('#factors');
  const adviceEl = $('#advice');

  // Init
  $('#year').textContent = new Date().getFullYear();
  if(startBtn){
    startBtn.addEventListener('click', () => {
      document.getElementById('predict').scrollIntoView({behavior:'smooth'});
      const ageInput = $('#age');
      if(ageInput) ageInput.focus();
    });
  }

  // Gauge helpers
  const R = 52; // radius in SVG
  const C = 2 * Math.PI * R; // ~326
  progress.style.strokeDasharray = String(C);
  progress.style.strokeDashoffset = String(C);

  function lerp(a,b,t){return a+(b-a)*t}
  function clamp(v,min,max){return Math.max(min, Math.min(max, v))}
  function colorForRisk(p){
    // Map 0->120 (green) down to 0 (red) in HSL
    const hue = lerp(120, 0, p/100);
    return `hsl(${hue} 80% 55%)`;
  }
  function setGauge(pct){
    const p = clamp(pct, 0, 100);
    const offset = C - (C * p) / 100;
    progress.style.strokeDashoffset = String(offset);
    const color = colorForRisk(p);
    progress.style.stroke = color;
    progress.style.filter = 'url(#glow)';
    gaugeText.textContent = `${Math.round(p)}%`;
  }

  // Simple illustrative model (client-only). Not medical.
  function computeRisk({age, gender, bp, chol, smoke, diab, fh}){
    let score = 0;
    const contributions = [];

    // Base risk from age
    const ageBase = (age - 20) * 0.5; // from ~0 to ~40
    score += ageBase; contributions.push({k:'Age', v:ageBase});

    // Blood pressure contribution
    const bpExcess = Math.max(0, bp - 120);
    const bpScore = bpExcess * 0.35; // up to ~35 @220
    score += bpScore; contributions.push({k:'Blood pressure', v:bpScore});

    // Cholesterol contribution
    const cholExcess = Math.max(0, chol - 180);
    const cholScore = cholExcess * 0.18; // up to ~30 @350
    score += cholScore; contributions.push({k:'Cholesterol', v:cholScore});

    // Binary risk factors
    if(smoke === 'yes'){ score += 12; contributions.push({k:'Smoking', v:12}); }
    if(diab === 'yes'){ score += 14; contributions.push({k:'Diabetes', v:14}); }
    if(fh === 'yes'){ score += 8; contributions.push({k:'Family history', v:8}); }

    // Gender modest modifier
    if(gender === 'male'){ score *= 1.08; contributions.push({k:'Gender (male)', v:score*0.08}); }

    // Convert to bounded percentage with logistic-ish squashing
    const pct = clamp((100 / (1 + Math.exp(-(score-50)/12))), 1, 97);

    // Confidence based on completeness & plausible ranges
    let confidence = 0.86;
    const saneAge = age >= 20 && age <= 90;
    const saneBp = bp >= 90 && bp <= 200;
    const saneChol = chol >= 120 && chol <= 320;
    [saneAge, saneBp, saneChol].forEach(ok => { confidence += ok ? 0.03 : -0.08 });
    confidence = clamp(Math.round(confidence*100)/100, 0.55, 0.96);

    contributions.sort((a,b)=>b.v-a.v);

    return { pct:Math.round(pct), confidence, contributions };
  }

  function renderFactors(list){
    factorsEl.innerHTML = '';
    list.slice(0,3).forEach(item => {
      const li = document.createElement('li');
      li.textContent = `${item.k}`;
      factorsEl.appendChild(li);
    });
  }

  function renderAdvice(risk, inputs){
    adviceEl.innerHTML = '';
    const tips = [];
    if(inputs.smoke==='yes') tips.push('Stop smoking and seek cessation support.');
    if(inputs.diab==='yes') tips.push('Work with a clinician to optimize blood sugar control.');
    if(inputs.bp>130) tips.push('Monitor blood pressure and reduce sodium (DASH diet).');
    if(inputs.chol>200) tips.push('Adopt a heart-healthy diet and discuss lipids with your clinician.');
    if(inputs.age>45) tips.push('Add 150+ minutes/week of moderate activity.');
    if(inputs.fh==='yes') tips.push('Consider earlier screening and routine follow-up.');
    if(tips.length < 3){
      tips.push('Aim for 7–8 hours of sleep and manage stress.');
      tips.push('Maintain a healthy weight and waist circumference.');
    }
    tips.slice(0,3).forEach(t => {
      const div = document.createElement('div');
      div.className = 'tip';
      div.textContent = t;
      adviceEl.appendChild(div);
    });
  }

  riskForm?.addEventListener('submit', (e) => {
    e.preventDefault();
    // Read inputs
    const age = Number($('#age').value || 0);
    const gender = String($('#gender').value || 'other');
    const bp = Number($('#bp').value || 0);
    const chol = Number($('#chol').value || 0);
    const smoke = String($('#smoke').value || 'no');
    const diab = String($('#diab').value || 'no');
    const fh = String($('#fh').value || 'no');

    // Basic client-side validation
    if(!age || !bp || !chol){
      predictBtn.disabled = false;
      alert('Please fill in age, blood pressure, and cholesterol.');
      return;
    }

    // Show loader
    loader.setAttribute('aria-busy','true');
    results.hidden = true;
    predictBtn.disabled = true;

    // Simulate async AI call
    setTimeout(() => {
      const out = computeRisk({age, gender, bp, chol, smoke, diab, fh});
      setGauge(out.pct);
      confidenceEl.textContent = `${Math.round(out.confidence*100)}%`;
      renderFactors(out.contributions);
      renderAdvice(out.pct, {age, gender, bp, chol, smoke, diab, fh});

      loader.setAttribute('aria-busy','false');
      results.hidden = false;
      predictBtn.disabled = false;

      // Smooth scroll to results
      results.scrollIntoView({behavior:'smooth', block:'start'});
    }, 1100 + Math.random()*400);
  });
})();
