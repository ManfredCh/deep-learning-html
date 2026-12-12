// 此算例采用行向量。所有示图都读取同一次 forward 的中间量。
function makeBook(spec) {
  const vector = (row,digits=3) => '['+row.map(v=>fixed(v,digits)).join('  ')+']';
  const inner = (a,b) => a.reduce((sum,x,i)=>sum+x*b[i],0);
  const transpose = m => m[0].map((_,j)=>m.map(row=>row[j]));
  const mul = (a,b) => {
    const columns=transpose(b);
    return a.map(row=>columns.map(col=>inner(row,col)));
  };
  const zip = (a,b,f) => a.map((row,i)=>row.map((x,j)=>f(x,b[i][j])));
  const add = (a,b) => zip(a,b,(x,y)=>x+y);
  const rms = x => x.map(row=>row.map(v=>v/Math.sqrt(inner(row,row)/row.length+1e-5)));
  const split = (m,h) => m.map(row=>row.slice(2*h,2*h+2));
  const rotate = m => m.map(([a,b],i)=>[a*Math.cos(i)-b*Math.sin(i),a*Math.sin(i)+b*Math.cos(i)]);
  function forward(x,b,mode) {
    const norm=rms(x);
    function project(tag) {
      const base=mul(norm,b[tag]);
      if (tag==='k') return {base,out:base};
      const low=mul(norm,b['a'+tag]);
      const delta=mul(low,b['b'+tag]).map(row=>row.map(v=>.5*v));
      return {base,low,delta,out:add(base,delta)};
    }
    const q=project('q'),k=project('k'),v=project('v');
    const heads=[0,1].map(h=>{
      const Q=rotate(split(q.out,h)),K=rotate(split(k.out,h)),V=split(v.out,h);
      const raw=mul(Q,transpose(K));
      const scores=raw.map(row=>row.map(x=>x/Math.sqrt(2)));
      const mask=scores.map((row,i)=>row.map((_,j)=>Math.abs(i-j)<=b.radius && (mode==='full'||j<=i)));
      const masked=scores.map((row,i)=>row.map((x,j)=>mask[i][j]?x:-Infinity));
      const exp=masked.map(row=>row.map(x=>Math.exp(x-Math.max(...row))));
      const den=exp.map(row=>row.reduce((sum,x)=>sum+x,0));
      const prob=exp.map((row,i)=>row.map(x=>x/den[i]));
      return {Q,K,V,raw,scores,mask,masked,exp,den,prob,y:mul(prob,V)};
    });
    const cat=heads[0].y.map((row,i)=>row.concat(heads[1].y[i]));
    const attn=mul(cat,b.o),post=add(x,attn),z=rms(post);
    const gate=mul(z,b.gate),up=mul(z,b.up);
    const active=gate.map(row=>row.map(x=>x/(1+Math.exp(-x))));
    const product=zip(active,up,(a,b)=>a*b),down=mul(product,b.down);
    return {x,b,norm,q,k,v,heads,cat,attn,post,z,gate,up,active,product,down,out:add(post,down)};
  }
  const tabs=[['stack','整网与单层'],['projection','投影与 RoPE'],['attention','注意力逐项'],['ffn','SwiGLU 与残差']];
  const options=[
    ['mode','可见域',model.modes.map(m=>[m.id,m.title]),'ar'],
    ['layer','展开层',spec.blocks.map((b,i)=>[i+1,'L'+(i+1)+' · '+(b.radius===1?'局部':'全域')]),2],
    ['head','注意力头',[[0,'h₀'],[1,'h₁']],0],
    ['query','查询行',[0,1,2,3].map(i=>[i,'q'+i]),2],
    ['key','键位置',[0,1,2,3].map(i=>[i,'k'+i]),1],
    ['branch','投影支路',[['q','Q'],['k','K'],['v','V']],'q'],
  ];
  function visible(panel,key) {
    if (key==='branch') return panel==='projection';
    if (key==='head') return panel!=='ffn';
    if (key==='key') return panel==='attention';
    return true;
  }
  function page(panel,selected) {
    let input=spec.input;
    const layers=spec.blocks.map(b=>{
      const layer=forward(input,b,selected.mode);
      input=layer.out;
      return layer;
    });
    const n=+selected.layer,h=+selected.head,i=+selected.query,j=+selected.key;
    const b=spec.blocks[n-1],a=layers[n-1],head=a.heads[h];
    const tag=selected.branch;
    const local=b.radius===1;
    const allowed=head.mask[i].flatMap((on,key)=>on?['k'+key]:[]);
    const mode=selected.mode==='ar'?'因果':'双向';
    const position='L'+n+' · '+(local?'邻域半径 1':'全域')+' · '+mode+' · 第 '+(i+1)+' 个位置';
    const evidence='前向复算 · 内嵌 atlas.input 和 atlas.blocks['+(n-1)+']，无偏置。序列长 4，宽度 4，两个头各 2 维。投影矩阵按右乘存储。\n'+
      'RMSNorm 增益为 1，ε = 10⁻⁵。RoPE 作用于每头的一对通道，按位置 t 旋转 t 弧度。Q、V 使用秩 2 的并联增量，缩放 0.5。\n'+
      '六层半径依次为 '+spec.blocks.map(row=>row.radius).join('、')+'，仅保留 |i−j| ≤ 半径，因果模式另加 j ≤ i。六层参数彼此独立。计算时保留原始精度，仅显示时舍入。\n'+
      '本层残差输出 X⁺['+i+'] = '+vector(a.out[i],6)+'\n最终第六层输出 X⁶['+i+'] = '+vector(layers.at(-1).out[i],6);
    function switcher(p,x,y,w,name,target) {
      p.choose('sheet',target,name,()=>p.op(x,y,w,32,name,'','dark'));
    }
    function layerPanel(p) {
      const {box,text,wire,op,linear,dot,join,region,grid,choose}=p;
      region(14,14,201,862,'模型堆叠');
      text(30,64,'T = 4   D = 4   H = 2','code','start');
      grid(30,82,spec.input,42,23,{active:i,chooseRow:'query',kind:'q'});
      text(114,199,'输入 X⁰ · 4 × 4','code');
      wire([[114,206],[114,226]]);
      layers.forEach((row,index)=>{
        const y=227+index*79;
        const chosen=index+1===n;
        const kind=chosen?'dark':row.b.radius===1?'op':'q';
        choose('layer',index+1,'展开第 '+(index+1)+' 层',()=>{
          op(30,y,168,54,'L'+(index+1)+'  '+(row.b.radius===1?'局部注意力':'全域注意力'),'Q / V 低秩支路 · r = 2',kind);
        },chosen);
        wire([[114,y+54],[114,y+78]]);
      });
      op(30,701,168,40,'最终隐藏状态 X⁶','4 × 4','base');
      grid(30,757,layers.at(-1).out,42,24,{kind:'k',active:i,chooseRow:'query'});
      const selectedY=254+(n-1)*79;
      wire([[198,selectedY],[225,selectedY],[225,39],[244,39]],'q',true,true);
      region(242,14,934,430,'L'+n+'  归一化、投影与分头','省略批次轴 · 高亮索引 '+i+'，从 0 计数');
      op(589,62,246,40,'层输入 X','4 个位置 × 4 个通道','base');
      wire([[712,102],[712,118]]);
      op(593,119,238,39,'RMSNorm₁','Z = X / √(mean(X²) + ε)','plain');
      wire([[712,158],[712,180]],'plain',false);
      wire([[399,180],[1027,180]],'plain',false);
      wire([[835,82],[1190,82],[1190,877],[728,877]],'merge',true,true);
      text(1168,71,'X · 残差路径','small','end',colors.merge[2]);
      for (const [x,key] of [[399,'q'],[712,'k'],[1027,'v']]) {
        const name=key.toUpperCase();
        dot(x,180);
        wire([[x,180],[x,201]],key);
        const plus=key==='k'?'Wk':'W'+key+' + 0.5 A B';
        choose('branch',key,'查看 '+name+' 投影',()=>{
          linear(x-96,202,192,name+' 投影 · '+plus,'4 × 4 → 4 × 4',key);
        });
        wire([[x,247],[x,264]],key);
        op(x-87,265,174,33,'拆成 2 头 · 取 h'+h,'',key);
        wire([[x,298],[x,315]],key);
        op(x-89,316,178,34,key==='v'?'V · 保留原值':name+' · 逐位置 RoPE','',key==='v'?'v':'pose');
        wire([[x,350],[x,370]],key);
        const m=key==='q'?head.Q:key==='k'?head.K:head.V;
        grid(x-93,371,[m[i]],93,29,{kind:key,active:0});
        text(x,420,name+'['+i+'] · 每头 2 维','small');
      }
      switcher(p,273,65,181,'展开投影与旋转','projection');
      region(242,458,934,350,'单头注意力 · h'+h);
      text(1126,486,'点积 → 掩码 → 归一化 → 读 V','small','end');
      // 连线从三路端口继续，沿矩阵间空隙送到实际消费者。
      wire([[399,423],[399,451],[526,451],[526,505]],'q');
      wire([[712,423],[712,451],[670,451],[670,505]],'k');
      wire([[1027,423],[1027,451],[1155,451],[1155,707],[1095,707]],'v');
      op(452,506,292,37,'Q Kᵀ / √2','[4, 2] × [2, 4] → [4, 4]','q');
      wire([[452,524],[375,524],[375,565]],'q');
      text(355,558,'缩放分数','small','end');
      grid(272,566,head.scores,51,27,{kind:'q',active:i,chooseRow:'query'});
      text(599,555,'M · '+mode+(local?' ∩ 局部':''),'label');
      grid(502,566,head.mask.map(row=>row.map(on=>on?'0':'−∞')),48,27,{kind:'pose',active:i,chooseRow:'query'});
      text(489,625,'+','heading');
      wire([[694,620],[715,620]],'pose');
      op(716,603,91,34,'softmax','','op');
      wire([[807,620],[828,620]],'k');
      text(961,555,'行概率 P · 可点选','label');
      grid(829,566,head.prob,65,27,{kind:'k',active:i,chooseRow:'query',heat:true});
      wire([[959,674],[959,686]],'k');
      op(826,687,268,40,'P × V','读取 '+allowed.join('  '),'v');
      wire([[826,707],[776,707],[776,738],[712,738],[712,751]],'v');
      text(273,708,'q'+i+' 的读出   '+vector(head.y[i]),'code','start');
      choose('head',1-h,'切到另一注意力头',()=>{
        op(273,727,250,47,'并行计算 · h'+(1-h),vector(a.heads[1-h].y[i]),'k');
      });
      wire([[523,750],[550,750],[550,776],[588,776]],'k');
      op(589,752,246,47,'按头拼接 · h₀ ∥ h₁','4 × 4','base');
      switcher(p,876,756,220,'展开点积与逐项读出','attention');
      wire([[712,799],[712,810]]);
      linear(621,811,182,'输出投影 Wₒ','4 × 4 · 无偏置');
      wire([[712,856],[712,861]],'base');
      join(712,877,'+');
      text(739,901,'R = X + concat(Y) Wₒ','code','start');
      region(242,916,934,416,'第二条残差 · 门控前馈','中间宽度 8 · 两个投影并行');
      wire([[712,892],[712,963]]);
      op(610,964,204,38,'RMSNorm₂','4 × 4','plain');
      wire([[712,907],[1190,907],[1190,1244],[728,1244]],'merge',true,true);
      dot(712,907,'merge');
      wire([[712,1002],[712,1020]],'plain',false);
      dot(712,1020);
      wire([[712,1020],[504,1020],[504,1038]]);
      wire([[712,1020],[922,1020],[922,1038]]);
      linear(411,1039,186,'门投影 Wg','4 × 8','pose');
      linear(829,1039,186,'值投影 Wu','4 × 8','v');
      wire([[504,1084],[504,1098]],'pose');
      op(430,1099,148,30,'SiLU','','pose');
      wire([[504,1129],[504,1144],[696,1144]],'pose');
      wire([[922,1084],[922,1144],[728,1144]],'v');
      join(712,1144,'⊙');
      wire([[712,1159],[712,1171]]);
      linear(622,1172,180,'降维 Wd','8 × 4');
      wire([[712,1217],[712,1228]]);
      join(712,1244,'+');
      wire([[712,1259],[712,1273]]);
      op(548,1274,328,46,n===6?'送至最终隐藏状态':'送入 L'+(n+1),vector(a.out[i]),'k');
      switcher(p,887,1180,208,'展开门控与两次残差','ffn');
      region(14,895,201,437,'当前查询的路径');
      const samples=[['层输入',a.x[i]],['归一化',a.norm[i]],['多头合并',a.cat[i]],['第一次加回',a.post[i]],['FFN 输出',a.down[i]],['本层输出',a.out[i]]];
      samples.forEach(([label,row],k)=>{
        text(30,952+61*k,label,'small','start');
        grid(28,962+61*k,[row],43,24,{kind:k===5?'k':'base',shade:true});
      });
    }

    function projectionPanel(p) {
      const {text,grid,op,wire,linear,dot,join,region}=p;
      const name=tag.toUpperCase(),pr=a[tag],rot=tag!=='v',adapt=tag!=='k';
      const sampled=split(pr.out,h),result=rot?rotate(sampled):sampled;
      const normValue=Math.sqrt(inner(a.x[i],a.x[i])/4+1e-5);
      region(14,12,1172,217,'L'+n+' · 从一行输入得到投影前特征','点击矩阵行可以更换查询位置');
      grid(54,85,a.x,61,27,{kind:'base',active:i,chooseRow:'query',caption:'X · 本层输入'});
      wire([[298,139],[344,139]]);
      op(345,116,165,46,'平方 → 求均值','Σ x² / 4','base');
      wire([[510,139],[543,139]]);
      op(544,116,144,46,'加 ε 后开方','RMS = '+fixed(normValue,4),'op');
      wire([[688,139],[719,139]]);
      op(720,116,112,46,'逐通道除','x / RMS','plain');
      wire([[832,139],[873,139]]);
      grid(874,85,a.norm,66,27,{kind:tag,active:i,chooseRow:'query',caption:'Z · RMSNorm 输出'});
      region(14,243,1172,332,name+' 投影 · '+(adapt?'主权重与低秩增量相加':'主权重直接投影'),adapt?'A、B 为独立参数 · 秩 2 · 缩放 0.5':'该模型 K 投影无低秩增量');
      wire([[1006,193],[1006,234],[7,234],[7,362],[52,362]],tag);
      grid(53,345,[a.norm[i]],44,34,{kind:tag,active:0,caption:'Z['+i+']'});
      wire([[229,362],[284,362]],tag);
      if (adapt) dot(251,362,tag);
      grid(285,307,b[tag],54,27,{kind:tag,shade:true,caption:'主权重 W · 4 × 4'});
      wire([[501,362],[577,362]],tag);
      grid(578,345,[pr.base[i]],57,34,{kind:tag,active:0,caption:'Z W'});
      if (adapt) {
        wire([[251,362],[251,481],[284,481]],'pose');
        grid(285,445,b['a'+tag],54,25,{kind:'pose',shade:true,caption:'A · 4 × 2'});
        wire([[393,481],[425,481]],'pose');
        grid(426,464,[pr.low[i]],59,34,{kind:'pose',active:0,caption:'Z A'});
        wire([[544,481],[577,481]],'pose');
        grid(578,454,b['b'+tag],49,27,{kind:'pose',shade:true,caption:'B · 2 × 4'});
        wire([[774,481],[805,481]],'pose');
        op(806,463,84,36,'× 0.5','','pose');
        wire([[890,481],[949,481],[949,378]],'pose');
        wire([[806,362],[933,362]],tag);
        join(949,362,'+');
        wire([[964,362],[986,362]],tag);
        text(755,542,'Δ'+name+'['+i+'] = '+vector(pr.delta[i],4),'code');
      } else {
        wire([[806,362],[986,362]],tag);
        text(591,470,'K = Z Wₖ，直接把主路结果交给拆头操作。','heading');
        text(591,507,'Q 和 V 的并联低秩增量可通过上方投影支路切换查看。','small');
      }
      linear(987,340,164,'拆成两头','4 → 2 × 2',tag);
      wire([[1069,385],[1069,412]],tag);
      grid(994,413,[pr.out[i].slice(0,2),pr.out[i].slice(2)],75,33,{kind:tag,active:h,chooseRow:'head'});
      text(1071,506,'取 h'+h+' 的两个通道','small');
      region(14,589,1172,247,rot?'位置旋转 · 每个头的一对通道':'值向量 · 沿位置原样保留',rot?'角度 = 位置索引 × 1 弧度':'本例 RoPE 只作用于 Q 和 K');
      wire([[1069,479],[1069,490],[1169,490],[1169,581],[7,581],[7,726],[54,726]],tag);
      grid(55,674,sampled,90,26,{kind:tag,active:i,chooseRow:'query',caption:'拆头后 '+name+' · 4 × 2'});
      wire([[235,726],[299,726]],tag);
      if (rot) {
        op(300,698,226,56,'取位置 '+i+' 的通道对',vector(sampled[i],4),tag);
        wire([[526,726],[585,726]],'pose');
        const c=Math.cos(i),s=Math.sin(i);
        grid(586,696,[[c,-s],[s,c]],79,30,{kind:'pose',shade:true,caption:'R('+i+') · 左乘列向量'});
        wire([[744,726],[924,726]],'pose');
        text(591,804,'['+fixed(sampled[i][0],3)+' cos t − '+fixed(sampled[i][1],3)+' sin t ,  '+fixed(sampled[i][0],3)+' sin t + '+fixed(sampled[i][1],3)+' cos t]','code');
      } else {
        op(300,698,446,56,'不旋转 V','数值沿原位置进入 V，供概率矩阵加权','v');
        wire([[746,726],[924,726]],'v');
      }
      grid(925,674,result,98,26,{kind:tag,active:i,chooseRow:'query',caption:name+' · h'+h+' 送往注意力'});
    }

    function attentionPanel(p) {
      const {text,grid,op,wire,region,join}=p;
      const {Q,K,V,raw,scores,mask,masked,exp,den,prob,y}=head;
      region(14,12,1172,278,'Q 与 K 在每个头内配对','高亮的点积取自 q'+i+' 和 k'+j+' · 当前分数 '+fixed(scores[i][j],5));
      grid(44,92,Q,76,31,{kind:'q',active:i,chooseRow:'query',caption:'Q · 可选查询行'});
      text(219,158,'×','major');
      grid(242,123,transpose(K),52,31,{kind:'k',column:j,caption:'Kᵀ · 2 × 4'});
      wire([[450,154],[494,154]]);
      grid(495,92,raw,57,31,{kind:'q',active:i,column:j,chooseRow:'query',caption:'QKᵀ · 未缩放'});
      wire([[723,154],[757,154]]);
      op(758,135,93,38,'÷ √2','','plain');
      wire([[851,154],[886,154]]);
      grid(887,92,scores,65,31,{kind:'q',active:i,column:j,chooseRow:'query',caption:'S · 缩放分数'});
      text(44,257,'S['+i+','+j+'] = ('+vector(Q[i],4)+' · '+vector(K[j],4)+') / √2 = '+fixed(scores[i][j],6),'code','start');
      region(14,306,1172,266,'稳定 softmax','可见键 '+allowed.join(' / '));
      wire([[1017,216],[1017,298],[255,298],[255,421]],'q');
      grid(36,375,mask.map(r=>r.map(ok=>ok?'0':'−∞')),46,31,{kind:'pose',active:i,chooseRow:'query',caption:'加性掩码 M'});
      wire([[220,437],[239,437]],'pose');
      join(255,437,'+');
      wire([[270,437],[279,437]],'merge');
      grid(280,375,masked.map(r=>r.map(x=>Number.isFinite(x)?x:'−∞')),54,31,{kind:'q',active:i,chooseRow:'query',caption:'S + M'});
      wire([[496,437],[541,437]]);
      op(542,408,116,58,'减行最大值','再取 exp','op');
      wire([[658,437],[689,437]],'op');
      grid(690,375,exp,49,31,{kind:'base',active:i,chooseRow:'query',caption:'未归一权重'});
      wire([[886,437],[935,437]]);
      text(912,425,'÷ Σ','small');
      grid(936,375,prob,54,31,{kind:'k',active:i,chooseRow:'query',heat:true,caption:'P · 行和为 1'});
      text(46,542,'第 '+i+' 行最大值 '+fixed(Math.max(...masked[i]),5)+'    分母 '+fixed(den[i],5)+'    P['+i+','+j+'] = '+fixed(prob[i][j],6)+'    '+(mask[i][j]?'参与当前读出':'被屏蔽，贡献为零'),'code','start');
      region(14,588,1172,269,'固定 q'+i+' · 每个键对两个值通道的贡献','点击 V 的任一行选择 k，检查被屏蔽与可见项');
      wire([[1045,499],[1045,580],[7,580],[7,721],[64,721]],'k');
      const weighted=V.map((v,row)=>v.map(x=>prob[i][row]*x));
      grid(65,659,prob[i].map(x=>[x]),91,31,{kind:'k',active:j,chooseRow:'key',caption:'P['+i+', : ]ᵀ'});
      text(190,726,'×','major');
      grid(224,659,V,83,31,{kind:'v',active:j,chooseRow:'key',caption:'V · h'+h});
      wire([[390,721],[471,721]],'v');
      grid(472,659,weighted,91,31,{kind:'op',active:j,chooseRow:'key',caption:'Pᵢⱼ × Vⱼ'});
      wire([[654,721],[707,721]],'op');
      op(708,699,107,44,'沿行求和','','op');
      wire([[815,721],[878,721]],'op');
      grid(879,701,[y[i]],111,40,{kind:'k',active:0,caption:'Y['+i+'] · 单头读出'});
      text(45,823,'键 k'+j+' 的贡献   '+fixed(prob[i][j],4)+' × '+vector(V[j],4)+' = '+vector(weighted[j],5),'code','start');
    }

    function ffnPanel(p) {
      const {text,grid,wire,join,op,region}=p;
      region(14,12,1172,250,'多头拼接、输出投影和第一条残差','选中位置 '+i+' · 所有矩阵按行向量相乘');
      grid(43,88,[a.heads[0].y[i]],70,32,{kind:'q',active:0,caption:'头 h₀'});
      grid(43,173,[a.heads[1].y[i]],70,32,{kind:'k',active:0,caption:'头 h₁'});
      wire([[183,104],[212,104],[212,133],[237,133]],'q');
      wire([[183,189],[212,189],[212,151],[237,151]],'k');
      grid(238,124,[a.cat[i]],54,36,{kind:'base',active:0,caption:'拼接 Y₀ ∥ Y₁'});
      text(480,149,'×','major');
      grid(505,91,b.o,48,26,{kind:'base',shade:true,caption:'Wₒ · 4 × 4'});
      wire([[697,143],[778,143]],'base');
      text(790,82,'X['+i+']','code');
      wire([[794,89],[794,127]],'merge');
      join(794,143,'+');
      wire([[809,143],[885,143]]);
      grid(886,125,[a.post[i]],65,36,{kind:'merge',active:0,caption:'第一次加回 R'});
      text(335,232,'X = '+vector(a.x[i])+'    O = '+vector(a.attn[i])+'    R = '+vector(a.post[i]),'code','start');
      region(14,280,1172,470,'RMSNorm₂ 与 SwiGLU','同一输入 Z₂ 进入两个独立投影');
      wire([[1016,161],[1016,271],[7,271],[7,351],[58,351]],'merge');
      op(59,327,198,49,'RMSNorm₂','Z₂ = R / RMS(R)','plain');
      wire([[257,351],[343,351]]);
      grid(344,333,[a.z[i]],78,36,{kind:'base',active:0});
      wire([[500,369],[500,397],[292,397],[292,426]],'pose');
      wire([[500,397],[882,397],[882,426]],'v');
      p.dot(500,397);
      op(180,427,224,41,'Wg · 4 × 8','门控投影','pose');
      op(770,427,224,41,'Wu · 4 × 8','值投影','v');
      wire([[292,468],[292,488]],'pose');
      wire([[882,468],[882,488]],'v');
      grid(56,489,[a.gate[i]],59,29,{kind:'pose',shade:true});
      grid(646,489,[a.up[i]],59,29,{kind:'v',shade:true});
      wire([[292,518],[292,540]],'pose');
      op(175,541,234,39,'SiLU(g) = g · σ(g)','','pose');
      wire([[292,580],[292,600]],'pose');
      grid(56,601,[a.active[i]],59,29,{kind:'pose',shade:true});
      wire([[528,615],[574,615]],'pose');
      wire([[882,518],[882,615],[606,615]],'v');
      join(590,615,'⊙');
      wire([[590,630],[590,661]]);
      grid(322,662,[a.product[i]],67,34,{kind:'op',shade:true});
      text(590,726,'8 个通道依次相乘 · SiLU(g) ⊙ u','label');
      region(14,763,1172,137,'降维与第二条残差','投影 8 → 4');
      wire([[590,696],[590,705],[7,705],[7,842],[69,842]],'op');
      op(70,823,167,38,'× Wd · 8 × 4','','base');
      wire([[237,842],[292,842]]);
      grid(293,824,[a.down[i]],76,36,{kind:'op',active:0});
      wire([[597,842],[686,842]]);
      join(702,842,'+');
      wire([[1016,271],[1194,271],[1194,803],[702,803],[702,826]],'merge',true,true);
      p.dot(1016,271,'merge');
      text(763,794,'R · 第二条残差','small','start');
      wire([[717,842],[802,842]]);
      grid(803,824,[a.out[i]],81,36,{kind:'k',active:0});
      text(965,883,'X⁺['+i+']','code');
    }
    const drawings={stack:layerPanel,projection:projectionPanel,attention:attentionPanel,ffn:ffnPanel};
    const captions={
      stack:'左侧选择层号，右侧查看同一层的三路投影、两头读出和两次残差。点击投影或深色按钮进入局部图。',
      projection:tag==='v'?'值分支并入低秩增量，经拆头后直接送到加权读出。':'投影后沿通道轴拆成两头，取 h'+h+' 的两个相邻通道。RoPE 使用原位置索引。',
      attention:'上方高亮的 q'+i+' 可以读取 '+allowed.join('、')+'。单头读出为 '+vector(head.y[i],5)+'，随后与另一头的结果按通道拼接。',
      ffn:'第一条残差加回层输入 X，第二条加回注意力后的 R。当前层输出将'+(n===6?'作为最终隐藏状态。':'直接送入 L'+(n+1)+'。')
    };
    return {width:1208,height:{stack:1350,projection:852,attention:872,ffn:914}[panel],
            position,caption:captions[panel],evidence,draw:drawings[panel]};
  }
  const link = (key,value,panel) => key==='branch' && panel==='stack' ? {sheet:'projection'} : {};
  return {tabs,options,visible,page,link,notesTitle:'等分权重校验',notes:s=>({view:'network',node:s.mode==='full'?'all':'causal',row:s.query})};
}
