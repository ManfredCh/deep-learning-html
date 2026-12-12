function makeBook(spec,params) {
  const layers=params.mode==='one'?1:2;
  const labels=['A','B','C'];
  const tabs=[['graph','图结构与传播'],['gather','逐边聚合'],['source','边表构建']];
  const options=[
    ['mode','执行轮数',model.modes.map(m=>[m.id,m.title]),'two'],
    ['round','展开轮次',Array.from({length:layers},(_,i)=>[i+1,'第 '+(i+1)+' 轮']),layers],
    ['target','接收节点',labels.map((name,i)=>[i,name]),1]
  ];
  function visible(panel,key) { return key!=='round' || panel!=='source'; }
  const vector=x=>'['+x.map(v=>fixed(v,4)).join('  ')+']';
  const sum=x=>x.reduce((v,w)=>v+w,0);
  function step(old) {
    const gathered=spec.edges.map(([src])=>old[src]);
    const messages=old.map((_,n)=>spec.edges.flatMap(([,dst],e)=>dst===n?[gathered[e]]:[]));
    const mean=messages.map(row=>sum(row)/row.length);
    const out=old.map((x,n)=>Math.max(0,x*spec.self+mean[n]*spec.neighbor));
    return {old,gathered,messages,mean,out};
  }
  function page(panel,state) {
    const results=[step(spec.values)];
    if (layers===2) results.push(step(results[0].out));
    const round=+state.round;
    const t=+state.target;
    const result=results[round-1];
    const neighbors=spec.edges.filter(([,target])=>target===t).map(([source])=>source);
    const letters=neighbors.map(k=>labels[k]).join('、');
    const pooled=sum(results.at(-1).out)/labels.length;
    const from=round===1?'H⁰':'H¹',to=round===1?'H¹':'H²';
    const modeLabel=layers===2?'两轮':'一轮';
    const evidence='构造图 A—B—C，四条有向消息。初始值 '+vector(spec.values)+'。每个节点先按入边求旧状态均值，之后同步更新。\n'+
      'hᵢ′ = ReLU('+spec.self+' × hᵢ + '+spec.neighbor+' × meanⱼ hⱼ)。各轮共用两个标量。图级读出是最后一轮三个节点的均值。\n'+
      '首轮 '+vector(results[0].out)+(layers===2?'，次轮 '+vector(results[1].out):'')+'，图级读出 '+fixed(pooled,6)+'。';
    function graph(p) {
      const {text,box,op,wire,grid,join,choose,dot,region}=p;
      region(14,12,1172,269,'三节点图 · 同步更新',modeLabel+'传播 · 点选轮次或接收节点');
      const xs=layers===2?[110,492,870]:[110,620];
      const stages=[spec.values,...results.map(data=>data.out)];
      const ring=['H⁰','H¹','H²'];
      stages.forEach((row,k)=>{
        const x=xs[k];
        text(x,73,ring[k]+(k===0?' · 输入':' · 第 '+k+' 轮'),'label');
        labels.forEach((name,n)=>{
          const y=86+54*n;
          const isTarget=n===t;
          const sends=k===round-1&&neighbors.includes(n);
          choose('target',n,'查看节点 '+name,()=>{
            op(x-56,y,112,35,name+'   '+fixed(row[n],4),'',isTarget?'dark':sends?'v':'plain');
          },isTarget);
        });
        if (k===0) return;
        const left=xs[k-1]+56,right=x-56,mid=(left+right)/2;
        choose('round',k,'查看第 '+k+' 轮',()=>{
          op(mid-88,129,176,58,'第 '+k+' 轮 · θ','汇总 → 加权 → 激活',k===round?'pose':'base');
        },k===round);
        for (let n=0;n<3;n++) {
          const y=103.5+54*n;
          wire([[left,y],[left+18,y],[left+18,145+13*n],[mid-89,145+13*n]],n===t?'k':'base');
          wire([[mid+88,145+13*n],[right-18,145+13*n],[right-18,y],[right-1,y]],n===t?'k':'base');
        }
        wire([[mid,244],[mid,188]],'pose',true,true);
      });
      const middle=(xs[0]+xs[1])/2;
      if (layers===2) wire([[middle,244],[(xs[1]+xs[2])/2,244]],'pose',false,true);
      text(layers===2?494:middle,265,'同一份 θ = ['+spec.self+', '+spec.neighbor+']','code');
      const last=xs.at(-1)+56;
      for (const y of [103.5,157.5,211.5]) wire([[last,y],[last+25,y],[last+25,157.5]],'k',false);
      dot(last+25,157.5,'k');
      wire([[last+25,157.5],[992,157.5]],'k');
      op(993,132,164,52,'全节点均值',fixed(pooled,6),'k');
      region(14,296,1172,471,'第 '+round+' 轮 · 从 '+letters+' 向 '+labels[t]+' 传递消息','以接收节点为行，源节点为列');
      text(202,365,'四条有向边','label');
      const pos=[[78,465],[213,541],[347,465]];
      spec.edges.forEach(([s,d])=>{
        const [x1,y1]=pos[s],[x2,y2]=pos[d];
        const dx=x2-x1,dy=y2-y1,len=Math.hypot(dx,dy);
        const tx=dx/len,ty=dy/len,offset=7;
        wire([[x1+tx*33-ty*offset,y1+ty*33+tx*offset],[x2-tx*34-ty*offset,y2-ty*34+tx*offset]],d===t?'v':'plain');
      });
      labels.forEach((name,n)=>{
        const [x,y]=pos[n];
        choose('target',n,'选择 '+name,()=>{
          const kind=t===n?'dark':neighbors.includes(n)?'v':'base';
          box(x-32,y-32,64,64,kind,32);
          text(x,y-2,name,'heading','middle',colors[kind][2]);
          text(x,y+16,result.old[n],'code','middle',colors[kind][2]);
        },n===t);
      });
      const A=labels.map((_,n)=>labels.map((_,m)=>spec.edges.some(([u,v])=>u===m&&v===n)?1:0));
      grid(450,415,A,54,44,{kind:'v',active:t,chooseRow:'target',caption:'邻接矩阵 A'});
      labels.forEach((name,k)=>text(431,442+44*k,name,'code'));
      text(643,488,'×','major');
      text(711,403,from,'label');
      result.old.forEach((value,k)=>{
        const chosen=neighbors.includes(k);
        box(674,415+k*44,75,44,chosen?'v':'plain',0);
        text(711,442+k*44,value,'code');
      });
      wire([[749,481],[785,481]]);
      grid(786,415,result.messages.map(m=>[sum(m)]),82,44,{kind:'v',active:t,chooseRow:'target',caption:'邻居和'});
      text(897,488,'÷','major');
      grid(926,415,result.messages.map(row=>[row.length]),63,44,{kind:'base',active:t,chooseRow:'target',caption:'入度'});
      wire([[989,481],[1057,481]]);
      grid(1058,415,result.mean.map(v=>[v]),86,44,{kind:'k',active:t,chooseRow:'target',caption:'均值 m'});
      wire([[1101,547],[1101,591],[690,591],[690,632]],'k');
      op(48,630,188,52,'节点 '+labels[t]+' 的旧值',String(result.old[t]),'base');
      wire([[236,656],[287,656]]);
      op(288,630,172,52,'× 自身权重 '+spec.self,String(result.old[t]*spec.self),'base');
      op(591,633,198,47,'× 邻居权重 '+spec.neighbor,String(result.mean[t]*spec.neighbor),'k');
      wire([[460,656],[512,656]]);
      wire([[591,656],[544,656]],'k');
      join(528,656,'+');
      wire([[528,671],[528,714],[847,714],[847,656],[880,656]]);
      op(881,630,244,52,'ReLU → '+to+'['+labels[t]+']',String(result.out[t]),'op');
      choose('sheet','gather','展开边表和归约',()=>op(66,703,281,36,'展开 gather 与目标归约','','dark'));
    }
    function gather(p) {
      const {text,wire,grid,region,box,op}=p;
      region(14,12,1172,354,'按源索引收集，再按目标分组','高亮所有发往 '+labels[t]+' 的边 · 四条消息均来自同一旧状态');
      text(121,96,from+' · 3 × 1','label');
      result.old.forEach((value,k)=>{
        const chosen=neighbors.includes(k);
        box(60,108+k*48,122,48,chosen?'v':'plain',0);
        text(121,137+k*48,labels[k]+'    '+value,'code');
      });
      wire([[182,180],[238,180]]);
      op(239,155,153,50,'gather','用 src 读取旧值','base');
      wire([[392,180],[438,180]]);
      const cols=['边编号','src','dst','消息值'];
      cols.forEach((label,col)=>text(480+82*col,78,label,'label'));
      spec.edges.forEach(([src,dst],k)=>{
        const y=91+k*45;
        p.choose('target',dst,'查看发往 '+labels[dst]+' 的边 '+k,()=>{
          [k,labels[src],labels[dst],result.gathered[k]].forEach((v,c)=>{
            box(439+c*82,y,82,45,dst===t?'v':'plain',0);
            text(480+c*82,y+27,v,'code');
          });
        },dst===t);
        const x=802+k*24;
        const offset=dst===1 ? (k===0?-10:10):0;
        const targetY=114+66*dst+offset;
        wire([[767,y+22],[x,y+22],[x,targetY],[942,targetY]],dst===t?'v':'quiet');
      });
      labels.forEach((name,n)=>op(943,90+n*66,205,48,'目标 '+name,result.messages[n].join(' + ')+' = '+sum(result.messages[n]),n===t?'dark':'plain'));
      text(45,324,'dst 决定消息写入哪一行。相同的源节点可能向多个目标发送相同的旧值。','small','start');
      region(14,384,1172,366,'按节点归约与同步写回','按行点击可切换计算对象');
      const values=labels.map((label,n)=>[label,...[result.old[n],sum(result.messages[n]),result.messages[n].length,
         result.mean[n],spec.self*result.old[n],spec.neighbor*result.mean[n],result.out[n]].map(v=>fixed(v,4))]);
      const titles=['目标','旧值','邻居和','度数','均值 m','自身项','邻居项','ReLU 后'];
      titles.forEach((label,n)=>text(115+138*n,470,label,'label'));
      grid(46,486,values,138,46,{kind:'op',active:t,chooseRow:'target'});
      text(48,671,'m('+labels[t]+') = ('+result.messages[t].join(' + ')+') / '+neighbors.length+' = '+fixed(result.mean[t],5),'code','start');
      text(48,714,to+'['+labels[t]+'] = ReLU('+spec.self+' × '+result.old[t]+' + '+spec.neighbor+' × '+result.mean[t]+') = '+result.out[t],'code','start');
    }
    function source(p) {
      const {text,grid,region,wire,op}=p;
      region(14,12,1172,290,'候选连接 → 清洗 → 有向消息','每条无向连接展开成两个方向');
      grid(49,94,[['A','B'],['B','A'],['B','C'],['C','C']],51,38,{caption:'原始 4 条'});
      wire([[151,170],[205,170]]);
      op(206,142,176,56,'剔除自环 C–C','自身项另行加权','merge');
      wire([[382,170],[434,170]]);
      op(435,142,201,56,'按端点排序去重','A–B 和 B–A 合并','op');
      wire([[636,170],[683,170]]);
      grid(684,132,[['A','B'],['B','C']],57,38,{caption:'保留 2 对',kind:'k'});
      wire([[798,170],[860,170]]);
      op(861,142,135,56,'双向展开','每对生成两条边','base');
      wire([[996,170],[1036,170]]);
      grid(1037,94,spec.edges.map(pair=>pair.map(v=>labels[v])),55,38,{caption:'src / dst'});
      region(14,321,1172,290,'固定目标 '+labels[t]+' · 从边表取出接收集合','沿入边对齐源节点特征');
      text(74,434,'src','code');
      text(74,489,'dst','code');
      grid(121,398,[[...spec.edges.map(e=>labels[e[0]])],[...spec.edges.map(e=>labels[e[1]])]],71,55,{kind:'v'});
      spec.edges.forEach((e,k)=>{
        if (e[1]===t) p.box(121+k*71,398,71,110,'v',0,{fill:'#eed08824',stroke:'#945c15','stroke-width':2});
      });
      wire([[405,453],[459,453]],'v');
      op(460,426,205,54,'按 dst = '+labels[t]+' 选列','索引从 0 开始','op');
      wire([[665,453],[715,453]],'v');
      op(716,426,173,54,'邻居集合',letters,'v');
      wire([[889,453],[936,453]]);
      op(937,426,199,54,'初始消息',vector(neighbors.map(n=>spec.values[n])),'k');
      text(48,561,'edge_index 的形状为 [2, 4]。特征矩阵行序固定为 A、B、C，两轮只更新特征。','label','start');
    }
    const pages={
      graph:[graph,783,'上方展开整网，下方显示选中轮次的旧状态和接收节点。橙色标记它的入边，深色标记接收者。'],
      gather:[gather,766,'从源行读取的值写入对应目标，按入度归一化后与自身项合并。'],
      source:[source,627,'输入为手工构造的无向图。先清洗，再分别建立两个方向的消息。']
    };
    const [draw,height,caption]=pages[panel];
    const position=panel==='source'?'初始边表 · 目标 '+labels[t]:'第 '+round+' 轮 · '+letters+' 传给 '+labels[t];
    return {draw,height,width:1200,position,caption,evidence};
  }
  return {tabs,options,visible,page,notesTitle:'逐节点查阅',notes:s=>({view:'operator',node:'mean'+s.round,row:s.target})};
}
