/* Offline OCR is a draft. Never insert server strings as HTML. */
(() => {
  const el = id => document.getElementById(id);
  let corners = [], image = null, runId = null, busy = false, ocrResult = null;
  let builtDimensions = null, overlay = [];
  const coordinate = x => x ? 'R'+x.row+'C'+x.col : '—';
  let draftStates=[], marks=[], actual=null, editing=null, revision=0, inspectTimer;
  const gridInputs = () => Array.from(el('grid').children);
  const pointAt = i => ({row:Math.floor(i/builtDimensions.cols)+1,col:i%builtDimensions.cols+1});
  const cellDraft = () => gridInputs().map((input,i)=>({
    state:ocrResult?.proposals[i]?.manualState || draftStates[i],
    value:input.value==='' ? null : Number(input.value)
  }));
  function paint(review=[]) {
    if (!builtDimensions) return;
    const issues=new Set(review.map(coordinate));
    cellDraft().forEach((cell,i)=>{
      const tile=el('boardTiles').children[i], label=coordinate(pointAt(i));
      const rank=marks.findIndex(c=>coordinate(c)===label)+1;
      const revealed=actual && coordinate(actual)===label;
      const flagged=issues.has(label) || cell.state==='UNCERTAIN' ||
        (cell.state==='OPENED' && cell.value===null);
      tile.className='board-tile '+(cell.state==='OPENED'?'is-open':'');
      tile.classList.toggle('is-uncertain',Boolean(flagged));
      tile.classList.toggle('is-candidate',rank>0);
      tile.classList.toggle('is-answer',Boolean(revealed));
      tile.firstElementChild.textContent=revealed ? actual.number :
        (cell.state==='OPENED' && cell.value!==null ? cell.value : '?');
      tile.lastElementChild.textContent=rank ? 'T'+rank : '';
      tile.disabled=Boolean(runId);
    });
  }
  function showRemaining() {
    clearTimeout(inspectTimer);
    const version=++revision;
    paint();
    if (!builtDimensions) {
      el('boardCounts').textContent='上傳照片或手動建立盤面';
      el('remainingDraft').textContent='';
      return;
    }
    inspectTimer=setTimeout(async()=>{
      try {
        const r=await api('/recognize/inspect',{...builtDimensions,cells:cellDraft()});
        if (version!==revision) return;
        paint(r.review);
        el('boardCounts').textContent=builtDimensions.rows+' × '+builtDimensions.cols+
          '　已開 '+r.opened_count+'　未開 '+r.unknown_count+'　待確認 '+r.review.length;
        el('remainingDraft').textContent=r.remaining_numbers ? '剩餘數字 '+(r.remaining_numbers.join('、') || '—') :
          '請先修正橘框格子，再確認剩餘數字。';
      } catch(e) {
        if (version===revision) el('remainingDraft').textContent=e.message;
      }
    },120);
  }
  function edit(index) {
    if (busy || runId) return;
    editing=index;
    const cell=cellDraft()[index], proposal=ocrResult?.proposals[index];
    el('cellTitle').textContent=coordinate(pointAt(index));
    el('cellHint').textContent=[proposal?.correction_reason, proposal?.value!=null ? '辨識原值 '+proposal.value : ''].filter(Boolean).join(' · ');
    el('cellState').value=cell.state;
    el('cellValue').max=gridInputs().length;
    el('cellValue').value=cell.value ?? '';
    el('cellEditor').showModal();
  }
  el('cancelCell').onclick=()=>el('cellEditor').close();
  el('editCell').onsubmit=e=>{
    e.preventDefault();
    const state=el('cellState').value, field=gridInputs()[editing];
    if (state==='OPENED' && !el('cellValue').value) {
      el('cellValue').focus();
      return;
    }
    draftStates[editing]=state;
    if (ocrResult) ocrResult.proposals[editing].manualState=state;
    field.value=state==='OPENED' ? el('cellValue').value : '';
    field.dispatchEvent(new Event('input'));
    el('cellEditor').close();
    if (ocrResult) renderOCR();
  };
  const dimensions = () => ({rows: Number(el('rows').value), cols: Number(el('cols').value)});
  function build(cells, proposals) {
    const {rows, cols} = dimensions();
    if (!Number.isInteger(rows) || !Number.isInteger(cols) || rows<1 || cols<1 || rows>100 || cols>100 || rows*cols>400) throw Error('最多 400 格');
    builtDimensions = {rows, cols};
    overlay = [];marks=[];actual=null;
    if (image) draw();
    el('result').hidden = true;
    runId = null;
    el('grid').replaceChildren();
    el('boardTiles').replaceChildren();
    el('boardTiles').style.setProperty('--cols', cols);
    draftStates=Array.from({length:rows*cols},(_,i)=>proposals?.[i]?.state || (cells?.[i]==null?'UNOPENED':'OPENED'));
    for (let i=0; i<rows*cols; i++) {
      const input = document.createElement('input');
      input.type='number'; input.inputMode='numeric'; input.min=1; input.max=rows*cols;
      input.className='form-control px-1 text-center'; input.value=cells?.[i] ?? '';
      input.setAttribute('aria-label', 'R'+(Math.floor(i/cols)+1)+'C'+(i%cols+1));
      input.addEventListener('input', () => {el('confirmed').checked=false;showRemaining();});
      el('grid').append(input);
      const tile=document.createElement('button');
      tile.type='button';tile.title=coordinate(pointAt(i));tile.setAttribute('aria-label',tile.title);
      tile.append(document.createElement('span'),document.createElement('small'));
      tile.onclick=()=>edit(i);el('boardTiles').append(tile);
    }
    el('confirmed').checked=false;showRemaining();
  }
  const board = () => {
    const dims=dimensions();
    if (builtDimensions?.rows !== dims.rows || builtDimensions?.cols !== dims.cols) throw Error('尺寸已更改，請重新建立表格');
    return {...dims,cells:Array.from(el('grid').children, i=>i.value==='' ? null : Number(i.value))};
  };
  async function api(path, body) {
    const options = body instanceof FormData ? {method:'POST',body} : body===undefined ? {} :
      {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)};
    const r = await fetch('/api/v1/layout'+path,options);
    const data = await r.json();
    if (!r.ok) throw Error(typeof data.detail==='string' ? data.detail : JSON.stringify(data.detail));
    return data;
  }
  function action(id, fn) {
    el(id).onclick = async () => {
      if(busy) return; busy=true; el(id).disabled=true; el('status').textContent='處理中…';
      const locked=(id==='predict' ? ['photo','rows','cols','target','confirmed'] :
        id==='recognize' ? ['photo','rows','cols','manualDimensions','ocrPrompt'] : []).map(el);
      locked.forEach(control=>control.disabled=true);
      try {const message=await fn(); el('status').textContent=typeof message==='string' ? message : '完成';}
      catch(e) {el('status').textContent=e.message;}
      finally {
        busy=false;el(id).disabled=false;
        locked.forEach(control=>control.disabled=false);
      }
    };
  }
  action('create',()=>{ocrResult=null;build();el('ocrReview').hidden=true;});
  for (const id of ['rows','cols']) el(id).addEventListener('input',()=>{
    el('manualDimensions').checked=true;el('confirmed').checked=false;
  });
  el('photo').onchange=()=>{
    const file=el('photo').files[0]; if(!file) return;
    ocrResult=null;overlay=[];corners=[];runId=null;showDiagnostics(null);
    el('ocrReview').hidden=true;el('result').hidden=true;el('confirmed').checked=false;
    el('grid').replaceChildren();el('boardTiles').replaceChildren();builtDimensions=null;showRemaining();
    const url=URL.createObjectURL(file), next=new Image();
    next.onload=()=>{
      URL.revokeObjectURL(url);
      if (el('photo').files[0]!==file) return;
      image=next;draw();
    };
    next.src=url;
  };
  function draw() {
    const canvas=el('photoCanvas'); canvas.hidden=false;
    canvas.width=image.width;canvas.height=image.height;
    const ctx=canvas.getContext('2d');ctx.drawImage(image,0,0);
    corners.forEach(([x,y],i)=>{ctx.fillStyle='red';ctx.beginPath();ctx.arc(x,y,Math.max(image.width/100,4),0,Math.PI*2);ctx.fill();ctx.font=(image.width/30)+'px sans-serif';ctx.fillText(i+1,x,y);});
    if (ocrResult?.image_lattice) {
      const stride=ocrResult.cols+1;
      overlay.forEach(({row,col}, index)=>{
        const first=(row-1)*stride+col-1;
        const points=[first,first+1,first+1+stride,first+stride].map(i=>ocrResult.image_lattice[i]);
        ctx.beginPath();ctx.moveTo(...points[0]);points.slice(1).forEach(p=>ctx.lineTo(...p));ctx.closePath();
        ctx.fillStyle='rgba(255, 193, 7, .45)';ctx.fill();
        ctx.strokeStyle='#aa4c00';ctx.lineWidth=Math.max(2,image.width/320);ctx.stroke();
        ctx.font='bold '+Math.max(14,image.width/45)+'px sans-serif';ctx.fillStyle='#241407';
        ctx.fillText(String(index+1),...points[3]);
      });
    }
  }
  el('photoCanvas').onclick=e=>{
    if(backend!=='legacy' || !image || corners.length>=4) return;
    const box=e.target.getBoundingClientRect();
    corners.push([(e.clientX-box.left)*image.width/box.width,(e.clientY-box.top)*image.height/box.height]);draw();
    el('ocrStatus').textContent='已選 '+corners.length+' / 4 個外角。';
  };
  el('resetCorners').onclick=()=>{corners=[];if(image) draw();};
  let controller=null;
  const phases={read:'讀取照片',prepare:'裁切、透視及影像前處理',dimensions:'確認盤面尺寸',
    model:'載入模型與分析照片 · 無法估計模型內部進度',output:'接收數字矩陣',
    validate:'驗證數字與格子數量',render:'顯示盤面'};
  function progress(event) {
    if (event.stage==='heartbeat') return;
    el('ocrPhase').textContent=phases[event.stage] || phases.model;
    if (event.rows && event.cols) {
      el('rows').value=event.rows;el('cols').value=event.cols;
    }
    if (event.total) el('ocrCellsDone').textContent=(event.completed ?? 0)+' / '+event.total+' 格';
    else if (event.completed!==undefined) el('ocrCellsDone').textContent=event.completed+' 格 / 尺寸待確認';
    if (event.stage==='output' && event.total) {
      const fraction=Math.min(99,Math.floor(100*event.completed/event.total));
      el('ocrBar').value=fraction;el('ocrPercent').textContent=fraction+'%（依輸出格數）';
      if (event.completed>=5 && event.completed<event.total && event.output_seconds>=1) {
        const eta=(event.total-event.completed)*event.output_seconds/event.completed;
        el('ocrETA').textContent='剩餘約 '+Math.ceil(eta)+' 秒（僅輸出階段）';
      }
    } else {
      el('ocrETA').textContent='';
    }
  }
  async function processor(signal) {
    try {
      const r=await fetch('/api/v1/layout/recognize/processor',{signal});
      if (r.ok) el('ocrProcessor').textContent='Ollama 配置 '+(await r.json()).mode;
    } catch(e) { /* Processor sampling is optional and can be cancelled. */ }
  }
  async function readOCR(data,signal) {
    const response=await fetch('/api/v1/layout/recognize/stream',{method:'POST',body:data,signal});
    if (!response.ok) throw Error((await response.json()).detail);
    const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer='';
    try {
      for (;;) {
        const {value,done}=await reader.read();
        if (done) throw Error('串流中斷，未取得完整盤面。');
        buffer+=value;
        let end;
        while ((end=buffer.indexOf('\n'))!==-1) {
          const line=buffer.slice(0,end);buffer=buffer.slice(end+1);
          if (!line) continue;
          const event=JSON.parse(line);
          if (event.stage==='error') throw Error(event.detail);
          if (event.stage==='result') return event.result;
          progress(event);
        }
      }
    } finally { await reader.cancel().catch(()=>{}); }
  }
  el('cancelOCR').onclick=()=>controller?.abort();
  action('warmupOCR',async()=>{
    el('ocrStatus').textContent='模型預熱中…';
    try {
      const r=await api('/recognize/warmup',{});
      el('ocrStatus').textContent='預熱完成 · '+r.processor.mode;
    } catch(e) {
      el('ocrStatus').textContent=e.message;throw e;
    } finally {refreshModel();}
  });
  function showDiagnostics(report) {
    el('ocrDiagnostics').hidden=!report;
    el('ocrShape').textContent='';
    el('ocrIssues').replaceChildren();
    el('ocrRawOutput').textContent=report?.raw_output ?? '';
    el('ocrSourceMatrix').textContent='';
    el('ocrSourceDetails').hidden=!report?.source_matrix;
    el('ocrSourceDetails').open=false;
    el('ocrRawDetails').open=Boolean(report?.issues.length);
    if (!report) return;
    const {expected,actual}=report;
    const wanted=expected ? expected.rows+' 列 × '+expected.cols+' 欄，'+expected.cells+' 格' : '自動';
    let observed='無法解析';
    if (actual.rows!==null) {
      const columns=actual.cols===null ?
        '各列欄數 '+actual.row_lengths.map(n=>n ?? '非陣列').join('、') : actual.cols+' 欄';
      observed=actual.rows+' 列 × '+columns+'，'+actual.cells+' 格'+(actual.partial ? '（僅已解析部分）' : '');
    }
    el('ocrShape').textContent='預期 '+wanted+'｜實際 '+observed;
    for (const item of [...report.issues,...(report.review || []).map(cell=>coordinate(cell)+' '+cell.reason)]) {
      const row=document.createElement('li');
      row.textContent=item;el('ocrIssues').append(row);
    }
    if (report.source_matrix) el('ocrSourceMatrix').textContent=JSON.stringify(report.source_matrix,null,2);
  }
  async function recognize(){
    const file=el('photo').files[0];if(!file) throw Error('請先選擇照片');
    if(backend==='legacy' && corners.length!==0 && corners.length!==4) throw Error('請選滿四個角或清除角點');
    const dims=dimensions(), data=new FormData();data.append('file',file);
    if (el('manualDimensions').checked) {data.append('rows',dims.rows);data.append('cols',dims.cols);}
    data.append('retain',el('retainOCR').checked);
    if(backend==='ollama' && el('ocrPrompt').value.trim()) data.append('prompt',el('ocrPrompt').value.trim());
    if(backend==='legacy' && corners.length===4) data.append('corners',JSON.stringify(corners));
    const started=performance.now();
    const streaming=backend==='ollama';
    showDiagnostics(null);
    el('confirmed').checked=false;
    el('ocrProgress').hidden=!streaming;
    el('ocrBar').value=0;el('ocrPercent').textContent='0%';el('ocrCellsDone').textContent='';
    el('ocrETA').textContent='';el('ocrProcessor').textContent='';
    progress({stage:'read'});
    el('ocrStatus').textContent='正在辨識照片…';
    controller=new AbortController();
    const signal=controller.signal;
    el('cancelOCR').hidden=!streaming;
    const tick=()=>{el('ocrElapsed').textContent=((performance.now()-started)/1000).toFixed(1)+' 秒';};
    tick();
    const timer=setInterval(tick,250);
    const sample=streaming ? setInterval(()=>processor(signal),3000) : null;
    if (streaming) processor(signal);
    let result;
    try {
      result=streaming ? await readOCR(data,signal) : await api('/recognize',data);
    } catch(e) {
      const message=signal.aborted ? '辨識已取消' : e.message;
      el('ocrStatus').textContent=message;
      el('ocrPhase').textContent=message;
      el('ocrETA').textContent='';
      throw Error(message);
    } finally {
      clearInterval(timer);clearInterval(sample);
      el('cancelOCR').hidden=true;controller=null;
      refreshModel();
    }

    if(el('photo').files[0]!==file) return;
    showDiagnostics(result.diagnostics);
    el('dimensionCandidates').replaceChildren();
    if(result.status==='needs_dimension_confirmation') {
      el('ocrStatus').textContent='無法可靠辨識尺寸，請選擇候選或輸入列與欄。';
      result.alternative_candidates.forEach(candidate=>{
        const button=document.createElement('button');
        button.className='btn btn-sm btn-outline-secondary';
        button.textContent=candidate.rows+' × '+candidate.cols;
        button.onclick=()=>{
          el('rows').value=candidate.rows;el('cols').value=candidate.cols;
          el('manualDimensions').checked=true;corners=candidate.corners;el('recognize').click();
        };
        el('dimensionCandidates').append(button);
      });
      throw Error('請確認尺寸');
    }
    if(result.status==='invalid_output') {
      ocrResult=null;builtDimensions=null;runId=null;
      el('grid').replaceChildren();el('boardTiles').replaceChildren();
      el('ocrReview').hidden=true;el('result').hidden=true;showRemaining();
      el('ocrPhase').textContent='無法建立草稿';
      el('ocrStatus').textContent='已保留 AI 原始輸出，請查看驗證原因。';
      return el('ocrStatus').textContent;
    }
    const draft=result.status==='needs_correction';
    if(!draft && result.status!=='needs_confirmation') throw Error(result.reason || '請選擇表格四個外角');
    el('rows').value=result.rows;el('cols').value=result.cols;
    ocrResult=result;
    build(result.cells.map((value, i)=>result.proposals[i].disputed ? null : value), result.proposals);
    renderOCR();
    if (streaming && !draft) {
      progress({stage:'render'});
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
      el('ocrBar').value=100;el('ocrPercent').textContent='100%';
      el('ocrPhase').textContent='盤面已顯示';
      const n=result.rows*result.cols;
      el('ocrCellsDone').textContent=n+' / '+n+' 格';
    }
    const elapsed=performance.now()-started;
    el('ocrElapsed').textContent=(elapsed/1000).toFixed(1)+' 秒';
    el('ocrTiming').hidden=!streaming;
    el('ocrTimingValues').textContent=JSON.stringify({...result.performance,browser_end_to_end_ms:elapsed},null,2);
    if (draft) {
      el('ocrPhase').textContent='待人工確認的草稿已顯示';
      el('ocrStatus').textContent='輸出未通過驗證，已保留原始矩陣與人工確認草稿。請對照原圖核對。';
      return el('ocrStatus').textContent;
    }
    el('ocrStatus').textContent='辨識完成 · '+(elapsed/1000).toFixed(1)+' 秒。請點選橘框格子確認。';
  }
  let backend='ollama';
  async function refreshModel() {
    try {
      const r=await api('/recognize/status');backend=r.backend;
      el('warmupOCR').hidden=backend!=='ollama';
      el('ocrPromptOptions').hidden=backend!=='ollama';
      el('retainOCR').parentElement.hidden=backend!=='legacy';
      el('resetCorners').hidden=backend!=='legacy';
      el('modelStatus').textContent=r.backend==='legacy' ? '備用 OCR 模式' :
        r.model+' · '+(r.connected ? (r.installed ? (r.busy?'執行中':'已連線、模型已安裝') : '已連線、模型未安裝') : '未連線')+
        (r.detail ? '。'+r.detail : '');
    } catch(e) {el('modelStatus').textContent=e.message;}
  }
  refreshModel();
  action('recognize',recognize);
  action('predict',async()=>{
    if(!el('confirmed').checked) throw Error('請先確認表格');
    const b=board(), values=b.cells.filter(value=>value!==null);
    if (new Set(values).size!==values.length || values.some(value=>!Number.isInteger(value) || value<1 || value>b.cells.length)) {
      throw Error('請校正重複的數字或 1～N 以外的值');
    }
    const unresolved = ocrResult?.proposals.find((p, index) =>
      b.cells[index] === null && (p.manualState || p.state) !== 'UNOPENED'
    );
    if (unresolved) throw Error(coordinate(unresolved)+' 請填入已刮數字，或確認該格未刮。');
    const conflicting = ocrResult?.proposals.find((p, index) =>
      p.manualState === 'UNOPENED' && b.cells[index] !== null
    );
    if (conflicting) throw Error(coordinate(conflicting)+' 已確認未刮，請清除數字或修正狀態。');
    const target=Number(el('target').value);
    const checked=await api('/recognize/inspect',{...dimensions(),cells:cellDraft(),target});
    if (checked.review.length) throw Error(coordinate(checked.review[0])+' '+checked.review[0].reason);
    const r=await api('/predict',{...b,cells:checked.cells,target,personal_test:true,
      physical_board_id:el('physicalBoardId').value.trim() || el('ocrSourceBoard').value.trim() || null,
      manufacturing_source_key:el('manufacturingSource').value.trim() || null});
    showPrediction(r);
    if (r.status==='ready') history.replaceState(null,'','?run='+r.run_id);
  });
  function showPrediction(r) {
    runId=r.run_id;el('target').dataset.frozen=r.target;el('result').hidden=false;
    el('ocrCells').querySelectorAll('input,select').forEach(control=>control.disabled=true);
    el('revealResult').textContent='';
    el('actualRow').value='';el('actualCol').value='';
    el('ranking').replaceChildren();el('models').replaceChildren();
    el('trace').textContent=JSON.stringify(r,null,2);
    el('researchPanel').hidden=true;el('researchDisclaimer').hidden=true;
    el('researchRows').replaceChildren();
    for (const id of ['remaining','probabilityEvidence','jointAssignment','advocate']) el(id).textContent='';
    overlay=[];if(image) draw();
    el('resolve').parentElement.classList.toggle('d-none',r.status!=='ready');
    if(r.status==='already_revealed') {el('summary').textContent='目標已揭露：'+coordinate(r);return;}
    const c=r.consensus, target=r.target_prediction;
    const bInfo=r.board_summary;
    marks=target.top5;actual=null;paint();
    const percent=value=>(value*100).toFixed(2)+'%';
    const probabilityLabel=r.probability_status==='calibrated_estimate' ? '估計機率'
      : r.probability_status==='manufacturing_prior' && r.alpha>0 ? '製造先驗' : null;
    const baseline=percent(1/bInfo.unknown);
    el('summary').textContent=bInfo.rows+' × '+bInfo.cols+'（'+bInfo.total_cells+' 格），已開 '+bInfo.opened+
      '、未開 '+bInfo.unknown+'。凍結 Run #'+r.run_id+'，目標 '+r.target+'，均勻基準每格 '+baseline+'。分歧 '+percent(c.disagreement_level)+'。';
    el('remaining').textContent='剩餘數字 '+r.number_order.join('、');
    el('probabilityEvidence').textContent='機率狀態 '+r.probability_status+'，證據 '+r.evidence_source+
      '（Level '+r.evidence_level+'）。製造盤 '+r.manufacturing_samples+'、fresh '+r.fresh_samples+
      '、真實 OOS '+r.real_oos_samples+'、α '+r.alpha.toFixed(3)+'。'+
      (r.calibration_method ? ' Log loss '+r.calibration_log_loss.toFixed(4)+'（基準 '+r.baseline_log_loss.toFixed(4)+
        '），Brier '+r.calibration_brier.toFixed(4)+'（基準 '+r.baseline_brier.toFixed(4)+'）。' : '');
    if (r.probability_status==='uniform_baseline') {
      el('probabilityEvidence').textContent+=' 正式機率：每個未知格均為 1/'+bInfo.unknown+'（'+baseline+'）。';
    }
    const personal=r.personal_research;
    const research=personal?.ranking || r.research_ranking;
    if (research) {
      el('researchTop').textContent=[1,3,5].map(k=>'Top-'+k+' '+research.slice(0,k).map(coordinate).join('、')).join('｜');
      el('researchAvailability').textContent=personal?.status==='ready' ? '' :
        '此盤目前顯示原研究排序。數字關係模型需為 8×5、剩 10 格且已載入研究模型。';
      const formal = new Map(c.ranking.map(cell => [coordinate(cell), cell.probability]));
      research.forEach((cell, index) => {
        const row = document.createElement('tr');
        [index+1, coordinate(cell), percent(formal.get(coordinate(cell))), cell.score.toFixed(5),
          ...['whole_board','numeric_relation','remaining_set','global_assignment']
            .map(key=>cell[key]?.toFixed(5) ?? '—')].forEach(value => {
          const col = document.createElement('td'); col.textContent=value; row.append(col);
        });
        el('researchRows').append(row);
      });
      el('researchPanel').hidden=false;el('researchDisclaimer').hidden=false;
    }
    el('jointAssignment').textContent='目標 Top‑1 '+coordinate(target.top1)+'，Hungarian '+coordinate(c.target_assignment)+
      (target.assignment_disagrees_with_top1 ? '（兩者位置不同）' : '')+'。'+
      c.assignment.map(x=>x.number+' → '+coordinate(x)).join('、');
    if (ocrResult?.rows===bInfo.rows && ocrResult?.cols===bInfo.cols) {overlay=research?.slice(0,3) || target.top3;if(image)draw();}
    [['Top 1',[target.top1]],['Top 3',target.top3],['Top 5',target.top5]].forEach(([label,items])=>{
      const group=document.createElement('div');group.className='w-100';
      const title=document.createElement('strong');title.textContent=label+' ';group.append(title);
      items.forEach((x,i)=>{const badge=document.createElement('span');badge.className='badge bg-secondary p-2 me-1 mb-1';badge.textContent=(i+1)+'. '+coordinate(x)+' 相對分數 '+x.score.toFixed(4)+(probabilityLabel?' · '+probabilityLabel+' '+percent(x.probability):'');group.append(badge);});
      el('ranking').append(group);
    });
    r.round1.forEach(p=>{
      const review=r.round2.find(x=>x.model===p.model), tr=document.createElement('tr');
      [p.model,p.status==='ready' ? coordinate(p.top1)+' → '+coordinate(review.after_top1) : 'not_ready',
        p.status==='ready' ? c.effective_vote_weight[p.model].toFixed(3) : '—',
        review ? review.disagreement_reasons.join(', ') : p.reason].forEach(value=>{
          const td=document.createElement('td');td.textContent=value;tr.append(td);
        });el('models').append(tr);
    });
    const d=r.devils_advocate;
    el('advocate').textContent='支持 '+d.support_models+' / 反對 '+d.oppose_models+'；替代候選 '+coordinate(d.alternative)+'；風險 '+d.risk+'：'+d.reasons.join(', ');
  }
  action('saveHistory',async()=>{
    if(!el('confirmed').checked) throw Error('請先確認完整表格');
    await api('/history',{...board(),source:el('source').value});
  });
  action('resolve',async()=>{
    if(!runId) throw Error('請先預測');
    const r=await api('/runs/'+runId+'/resolve',{row:Number(el('actualRow').value),col:Number(el('actualCol').value)});
    showOutcome(r,Number(el('target').dataset.frozen));
    el('trace').textContent+='\nActual outcome:\n'+JSON.stringify(r,null,2);
  });
  function showOutcome(r,number) {
    actual={...r.actual,number};paint();
    el('resolve').parentElement.classList.add('d-none');
    const hit = k => r.research[k] ? '命中' : '未命中';
    el('revealResult').textContent='已記錄 '+coordinate(r.actual)+'。'+
      (r.formal ? '正式機率 '+(r.formal.probability*100).toFixed(2)+'%；Hungarian '+(r.formal.hungarian_hit?'命中':'未命中')+'。' : '')+
      (r.research ? '研究 Top-1 '+hit('top1')+'、Top-3 '+hit('top3')+'、Top-5 '+hit('top5')+
        '；實際排名 '+r.research.actual_rank+'、MRR '+r.research.mrr.toFixed(4)+'。' : '');
  }
  const savedRun = new URLSearchParams(location.search).get('run');
  if (savedRun && /^[0-9]+$/.test(savedRun)) {
    api('/runs/'+savedRun).then(r=>{
      if (r.result.status!=='ready' || !r.result.board_summary) throw Error('此 Run 無法顯示預測');
      el('rows').value=r.request.rows;el('cols').value=r.request.cols;el('target').value=r.request.target;
      build(r.request.cells);showPrediction({run_id:r.run_id,...r.result});
      if (r.outcome) showOutcome(r.outcome,r.request.target);
    }).catch(e=>{el('status').textContent=e.message;});
  }
  function showEvaluation(r) {
    el('evaluation').textContent=JSON.stringify({status:r.status,aggregate:r.aggregate,
      individual_models:r.individual_models,probability_evaluation:r.probability_evaluation,discussion_gain:r.discussion_gain,
      discussion_improved:r.discussion_improved,warning:r.warning},null,2);
  }
  action('evaluate',async()=>showEvaluation(await api('/evaluation',{...dimensions(),max_folds:8,manufacturing_source_key:el('manufacturingSource').value.trim() || null})));
  action('getEvaluation',async()=>showEvaluation(await api('/evaluation?'+new URLSearchParams(dimensions()))));

  function renderOCR() {
    if(!ocrResult) return;
    el('ocrReview').hidden=false;el('ocrCells').replaceChildren();
    const perf=ocrResult.performance;
    el('ocrPerformance').textContent='整表 '+(perf.whole_board_ms/1000).toFixed(2)+' 秒；平均每格 '+perf.per_cell_ms.toFixed(0)+' ms；記憶體 '+(perf.rss_bytes ? (perf.rss_bytes/1048576).toFixed(1)+' MiB' : '未提供')+'。分數未校準，不是正確率。';
    ocrResult.proposals.forEach((p,index)=>{
      if(el('disputedOnly').checked && !p.disputed) return;
      const tr=document.createElement('tr');if(p.disputed)tr.className='table-warning';
      const td=document.createElement('td');td.textContent=coordinate(p);tr.append(td);
      const state=document.createElement('td'),select=document.createElement('select');select.className='form-select form-select-sm';select.dataset.index=index;
      ['OPENED','UNOPENED','UNCERTAIN'].forEach(value=>{const opt=document.createElement('option');opt.value=value;opt.textContent=value;select.append(opt);});
      select.disabled=Boolean(runId);
      select.value=p.manualState || p.state;
      select.onchange=()=>{
        if (busy || runId) {select.value=p.manualState || p.state;return;}
        p.manualState=select.value;el('confirmed').checked=false;showRemaining();
      };
      state.append(select);tr.append(state);
      const edit=document.createElement('td'), field=document.createElement('input');
      field.type='number';field.inputMode='numeric';field.min=1;field.max=ocrResult.rows*ocrResult.cols;
      field.className='form-control form-control-sm';field.style.minWidth='4rem';
      field.setAttribute('aria-label',coordinate(p)+' 人工校正數字');
      const gridField=el('grid').children[index];
      field.value=gridField.value;field.disabled=Boolean(runId);
      field.oninput=()=>{
        if (busy || runId) {field.value=gridField.value;return;}
        gridField.value=field.value;
        gridField.dispatchEvent(new Event('input'));
      };
      gridField.oninput=()=>{field.value=gridField.value;};
      edit.append(field);tr.append(edit);
      const values=[String(p.value ?? 'unknown')+' / '+(p.confidence?.toFixed(3) ?? '—'),
        p.raw_engines.map(x=>x.engine+': '+(x.candidates.map(c=>c.value+' ('+c.score.toFixed(2)+')').join(' / ')||x.status)).join('; '),
        p.corrected ? p.correction_reason : '—'];
      values.forEach(value=>{const cell=document.createElement('td');cell.textContent=value;tr.append(cell);});
      el('ocrCells').append(tr);
    });
    const engines=ocrResult.engines.map(x=>x.engine+': '+x.status+'（載入 '+x.load_seconds.toFixed(2)+' 秒）').join('; ');
    if(engines) el('ocrPerformance').textContent+=' '+engines;
  }
  el('disputedOnly').onchange=renderOCR;
  action('saveCorrections',async()=>{
    if(!ocrResult?.capture_id) throw Error('此照片未保留格子圖片，請勾選保留並重新辨識');
    if(!el('confirmed').checked) throw Error('請先確認數字與開格狀態');
    const b=board();
    if(b.rows!==ocrResult.rows || b.cols!==ocrResult.cols) throw Error('尺寸已變更，請重新辨識');
    const source=el('ocrSourceBoard').value.trim();if(!source) throw Error('請填寫實體表格來源 ID');
    const cells=ocrResult.proposals.map((p,index)=>({index,label:b.cells[index],
      state:b.cells[index]!==null ? 'OPENED' : (p.manualState || p.state),
      scenarios:Array.from(el('ocrScenarios').selectedOptions,o=>o.value)}));
    const r=await api('/ocr/corrections',{capture_id:ocrResult.capture_id,source_board:source,cells,auto_train:true});
    el('ocrBenchmarkResult').textContent=JSON.stringify(r,null,2);
  });
  action('ocrBenchmark',async()=>{
    const r=await api('/ocr/benchmark',{});
    el('ocrBenchmarkResult').textContent=JSON.stringify(r,null,2);
  });

})();
