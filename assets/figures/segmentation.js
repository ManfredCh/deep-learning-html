// 一次空间降采样的编码器–解码器。通道数、步幅和中间结果在各图中显式标注。
function makeBook(spec,params) {
  const train=params.mode!=='infer';
  const steps=[
    ['encoder','编码卷积',1,8,3,64],['down','最大池化'],['mid','低分辨率卷积',8,16,3,32],
    ['up','最近邻上采样'],['concat','跳连拼接'],['decode','解码卷积',24,8,3,64],
    ['logits','像素分类头',8,2,1,64],[train?'loss':'predict',train?'交叉熵':'像素类别']
  ];
  const tabs=[['unet','整网与逐层'],['kernel','卷积逐项'],['data','数据与筛选'],['objective',train?'损失与更新':'验证与读出']];
  const entries=[0,1,2].map(i=>[i,i+1]);
  const options=[
    ['mode','运行方式',model.modes.map(m=>[m.id,m.title]),'train'],
    ['layer','展开层',steps.map(([key,name],i)=>[key,'L'+(i+1)+' · '+name]),'encoder'],
    ['rowAt','输出行',entries,1],['colAt','输出列',entries,1],
    ['flip','同步水平翻转',[['yes','执行'],['no','跳过']],'yes'],
    ['pixel','选中像素',[[0,'左上'],[1,'右上'],[2,'左下'],[3,'右下']],1]
  ];
  function visible(panel,key) {
    return panel==='unet' ? key==='layer' : panel==='kernel' ? ['rowAt','colAt'].includes(key) :
           panel==='data' ? key==='flip'&&train : key==='pixel';
  }
  function page(panel,state) {
    const layer=steps.find(s=>s[0]===state.layer);
    const index=steps.indexOf(layer);
    const [id,name,cin,cout,kernel,side]=layer;
    const r=+state.rowAt,c=+state.colAt;
    const {image,kernel:kernelWeights,bias}=spec;
    const flipped=train && state.flip==='yes';
    const crop=(a,b)=>image.slice(a,a+3).map(row=>row.slice(b,b+3));
    const multiply=(a,b)=>crop(a,b).map((row,y)=>row.map((v,x)=>v*kernelWeights[y][x]));
    const sum=values=>values.reduce((total,v)=>total+v,0);
    const totals=multiply(r,c).map(sum);
    const pre=sum(totals)+bias;
    const result=[0,1,2].map(a=>[0,1,2].map(b=>Math.max(0,sum(multiply(a,b).flat())+bias)));
    const evidence='单级 U-Net 分割路径 · 轴序 NCHW。3×3 卷积使用步长 1、补边 1，带偏置。卷积核按 [Cout,Cin,Kh,Kw] 存储。\n'+
      '编码、瓶颈、解码、分类头依次有 80、1,168、1,736、18 个参数，合计 3,002。池化、拼接和上采样均没有参数。\n'+
      '筛选统计和像素为合成回归输入。卷积窗口仅展示原图内部的一个 5×5 区域。分类切片单独验证归约，训练预算按配置推算。';
    function network(p) {
      const {region,box,text,op,stack,wire,dot,choose}=p;
      region(14,12,1172,465,'单级 U 形网络 · 选择任意一层','虚线为高分辨率跳连 · 张量标签采用 C × H × W');
      function stage(x,y,w,h,num,desc,kind='base') {
        const [key,label]=steps[num-1];
        choose('layer',key,label,()=>op(x,y,w,h,'L'+num+'  '+label,desc,key===id?'dark':kind),key===id);
      }
      stack(42,107,74,74,1,'base','灰度输入','1×64×64');
      wire([[116,144],[149,144]]);
      stage(150,118,143,52,1,'3×3 · 1 → 8');
      wire([[293,144],[326,144]]);
      stack(327,107,74,74,3,'q','特征 E','8×64×64');
      wire([[411,144],[754,144]],'merge',true,true);
      text(585,132,'E 的 8 个通道原样保留','label','middle',colors.merge[2]);
      dot(435,144,'merge');
      wire([[435,144],[435,249],[263,249],[263,286]],'q');
      stage(193,287,140,52,2,'2×2 · stride 2','op');
      wire([[333,313],[373,313]]);
      stack(374,290,47,47,3,'q','下采样','8×32×32');
      wire([[431,313],[470,313]]);
      stage(471,287,169,52,3,'3×3 · 8 → 16');
      wire([[640,313],[675,313]]);
      stack(676,290,47,47,5,'k','瓶颈特征','16×32×32');
      wire([[743,313],[777,313]]);
      stage(778,287,146,52,4,'H、W 各 × 2','op');
      wire([[851,287],[851,243],[829,243],[829,171]],'k');
      text(835,232,'U · 16×64×64','code','start');
      stage(755,118,149,52,5,'8 + 16 = 24','merge');
      wire([[904,144],[950,144]]);
      stack(951,107,74,74,5,'pose','拼接 C','24×64×64');
      wire([[1045,144],[1082,144],[1082,234]]);
      stage(1003,235,158,50,6,'3×3 · 24 → 8');
      wire([[1082,285],[1082,317]]);
      stage(1003,318,158,50,7,'1×1 · 8 → 2');
      wire([[1082,368],[1082,412],[923,412]]);
      stage(762,387,160,50,8,train?'全像素均值':'沿类别轴 argmax','k');
      if (train) {
        op(433,398,211,37,'整数标签 Y · 64×64','','pose');
        wire([[644,416],[761,416]],'pose',true,true);
      }
      text(41,450,'图中空间深度用叠片示意，真实通道数见各张量标注。','small','start');
      region(14,491,1172,342,'L'+(index+1)+' · '+name+' 内部',cin?'每个输出通道独立有一个卷积核和一个偏置':'按真实输入与输出轴展开');
      if (cin) {
        const term=kernel*kernel*cin;
        const params=(term+1)*cout;
        const count=side*side*cout*term;
        stack(56,619,64,64,3,'q','输入通道',cin+'×'+side+'×'+side);
        wire([[130,651],[181,651]]);
        op(182,630,144,42,'展开局部窗口',term+' 个输入值','base');
        wire([[326,651],[364,651]]);
        op(365,630,136,42,'逐元素乘','Cᵢₙ × K × K','op');
        op(335,545,196,42,'卷积权重 W',cout+'×'+cin+'×'+kernel+'×'+kernel,'v');
        wire([[433,587],[433,629]],'v');
        wire([[501,651],[538,651]]);
        op(539,630,121,42,'归约求和',term+' → 1','op');
        wire([[660,651],[700,651]]);
        p.join(716,651,'+');
        op(665,545,102,42,'偏置 b',cout+' 维','v');
        wire([[716,587],[716,635]],'v');
        wire([[731,651],[781,651]]);
        op(782,630,150,42,id==='logits'?'保留 logits':'ReLU',id==='logits'?'两个类别':'max(0, x)','op');
        wire([[932,651],[1011,651]]);
        stack(1012,619,64,64,4,'k','输出通道',cout+'×'+side+'×'+side);
        text(45,773,'参数量   ('+term+' + 1) × '+cout+' = '+params.toLocaleString('en-US'),'code','start');
        text(45,801,'每图卷积乘加   '+side+'² × '+cout+' × '+term+' = '+count.toLocaleString('en-US')+' MAC','code','start');
        if (id==='encoder') choose('sheet','kernel','展开一个卷积窗口',()=>op(877,767,265,38,'展开 3×3 窗口与数值','','dark'));
      } else if (id==='concat') {
        for(const [k,x,w,kind] of [[0,61,336,'q'],[1,397,672,'k']]) {
          const num=w/42;
          text(x+w/2,591,k?'U · 16 个通道':'E · 8 个通道','label');
          for(let channel=0;channel<num;channel++) {
            box(x+42*channel,606,40,54,kind,3);
            text(x+42*channel+20,637,channel+(k?8:0),'code');
          }
        }
        wire([[229,660],[229,696],[489,696],[489,722]],'q');
        wire([[733,660],[733,696],[643,696],[643,722]],'k');
        op(320,723,492,58,'cat([E, U], dim=1) → 24 × 64 × 64','沿通道轴拼接 · 两路的空间索引逐点对齐','merge');
      } else if (id==='down'||id==='up') {
        const small=[[1,3],[0,2]];
        const large=id==='down'?[[1,0,0,2],[0,0,1,3],[0,0,0,1],[0,0,2,0]]:[[1,1,3,3],[1,1,3,3],[0,0,2,2],[0,0,2,2]];
        const down=id==='down';
        p.grid(115,598,down?large:small,down?54:108,down?36:72,{kind:'q',shade:true,caption:down?'4×4 局部输入':'2×2 局部输入'});
        wire([[331,670],[439,670]]);
        op(440,641,300,58,down?'每个 2×2 窗口取最大值':'每个数复制到 2×2 区域',down?'步长 2 · 每通道独立':'最近邻 · 每通道独立','op');
        wire([[740,670],[854,670]]);
        p.grid(855,598,down?small:large,down?108:54,down?72:36,{kind:'k',shade:true,caption:down?'2×2 输出':'4×4 输出'});
        text(594,789,down?'宽高减半，8 个通道保留。':'宽高翻倍，16 个通道保留。','label');
      } else {
        op(72,625,231,53,'像素 logits','[B,2,64,64]','base');
        wire([[303,651],[410,651]]);
        op(411,625,273,53,train?'log-softmax → 按标签取值':'argmax(dim=1)',train?'每像素负对数似然':'返回整数类别','op');
        wire([[684,651],[774,651]]);
        op(775,625,337,53,train?'沿 B、H、W 归约为标量':'得到同尺寸掩码',train?'每个有效像素权重相同':'[B,64,64]','k');
        choose('sheet','objective','逐像素复算',()=>op(472,734,242,38,'逐像素复算','','dark'));
      }
    }
    function convolution(p) {
      const {text,grid,wire,join,op,region,box,choose}=p;
      region(14,12,1172,334,'从一块输入定位一个输出像素','从 1 计数 · 点击右侧任一输出格，跟踪对应的 9 个像素');
      grid(53,90,image,42,42,{kind:'q',shade:true,caption:'输入裁片 · 5 × 5'});
      box(53+42*c,90+42*r,126,126,'q',2,{fill:'#337dbe14',stroke:'#245d95','stroke-width':3});
      wire([[263,195],[333,195]],'q');
      grid(334,132,crop(r,c),44,42,{kind:'q',shade:true,caption:'取 3×3 窗口'});
      text(512,201,'⊙','major');
      grid(557,132,kernelWeights,44,42,{kind:'v',shade:true,caption:'本输出通道的卷积核'});
      wire([[689,195],[738,195]],'v');
      op(739,166,189,57,'求和 → 加偏置 → ReLU','偏置 '+bias,'op');
      wire([[928,195],[988,195]]);
      text(1065,118,'内部输出 · 3 × 3','label');
      result.forEach((row,y)=>row.forEach((value,x)=>{
        const on=r===y && c===x;
        choose('cell',y*3+x,'输出行 '+(y+1)+' 列 '+(x+1),()=>{
          box(989+49*x,132+42*y,49,42,on?'dark':'op',1);
          text(1013.5+49*x,158+42*y,value,'label','middle',on?'#fff':'#234c46');
        },on);
      }));
      text(1062,286,'E['+(r+1)+','+(c+1)+'] = '+result[r][c],'code');
      region(14,360,1172,380,'九项乘加与激活','运算采用互相关的核方向');
      for(let row=0;row<3;row++) {
        const y=439+78*row;
        for(let x=0;x<3;x++) {
          const pixel=image[r+row][c+x],k=kernelWeights[row][x];
          op(48+156*x,y,135,47,pixel+' × ('+k+')',String(pixel*k),'q');
          if(x<2) text(194+156*x,y+30,'+','heading');
        }
        wire([[495,y+24],[545,y+24]]);
        op(546,y,94,47,'行和 '+totals[row],'','base');
        const yy=517+24;
        wire([[640,y+24],[674,y+24],[674,yy]],'base',false);
      }
      p.dot(674,541);
      wire([[674,541],[704,541]]);
      op(705,517,105,47,'Σ = '+sum(totals),'','op');
      wire([[810,541],[845,541]]);
      join(861,541,'+');
      op(808,436,106,40,'b = '+bias,'','v');
      wire([[861,476],[861,525]],'v');
      wire([[876,541],[921,541]]);
      op(922,517,189,47,'ReLU('+pre+')',String(result[r][c]),'k');
      text(49,694,'E['+(r+1)+','+(c+1)+'] = max(0, '+totals.map(x=>'('+x+')').join(' + ')+' + ('+bias+')) = '+result[r][c],'code','start');
    }
    function data(p) {
      const {text,grid,wire,op,box,region}=p;
      region(14,12,1172,333,'从候选到独立样本','固定输入 · 串行执行，每对样本只记首个排除原因');
      const stages=[['候选图像与标签','960 对'],['尺寸与类别有效','948 对'],['内容去重后','900 对'],['按场景划分','训练 800 · 验证 100']];
      stages.forEach(([title,count],idx)=>{
        const x=44+283*idx;
        op(x,82,220,49,title,count,idx===3?'k':'base');
        if (idx) wire([[x-63,106],[x-1,106]]);
      });
      const reasons=[['移除 12 对 · 1.25%','逐对解码并检查图像、标签尺寸','64×64 同尺寸，标签只含 0/1','阻止错配标签进入像素监督'],['移除 48 对 · 5.06%','联合摘要分组，保留最小编号','分母为尺寸检查后的 948 对','避免重复曝光及跨集合泄漏']];
      reasons.forEach(([title,...notes],index)=>{
        const x=314+283*index;
        wire([[x+123,131],[x+123,185]],'merge');
        box(x,186,246,121,'merge',7);
        text(x+123,211,title,'label');
        notes.forEach((s,k)=>text(x+123,239+k*23,s,'small'));
      });
      text(155,187,'独立样本留存','label');
      box(48,205,214,18,'quiet',3);
      box(48,205,214*900/960,18,'k',3);
      text(155,249,'900 / 960 = 93.75%','code');
      wire([[1003,131],[1003,167],[954,167],[954,203]],'k');
      wire([[1003,167],[1091,167],[1091,203]],'k');
      op(900,204,108,56,'训练池','800 对',train?'dark':'plain');
      op(1037,204,108,56,'验证池','100 对',train?'plain':'dark');
      text(1021,297,'同一场景留在同一集合','small');
      region(14,360,1172,405,'同步预处理 · 一对图像与标签','5 × 5 为样本局部示意 · 图像按 NCHW 组批');
      const mask=image.map(row=>row.map(value=>value?1:0));
      const pixels=image.map((row,y)=>row.map((value,x)=>(value?174:24)+5*y+3*x));
      const transform=m=>m.map(row=>flipped?row.slice().reverse():row);
      for (const [y,src,kind,title] of [[432,pixels,'q','灰度图'],[589,mask,'k','标签']]) {
        grid(52,y,src,39,24,{kind,shade:true,caption:title});
        wire([[247,y+60],[300,y+60]],kind);
        op(301,y+38,163,44,flipped?'左右翻转':'保留原坐标',train?'同一个随机决策':'验证固定预处理',kind);
        wire([[464,y+60],[518,y+60]],kind);
        grid(519,y,transform(src),40,24,{kind,shade:true,caption:flipped?'沿宽度反序':'列序保持'});
        wire([[719,y+60],[769,y+60]],kind);
        op(770,y+35,143,50,title==='灰度图'?'float / 255':'保留整数',title==='灰度图'?'归一化':'类别索引','op');
        wire([[913,y+60],[957,y+60]],kind);
        op(958,y+35,200,50,title==='灰度图'?'送入编码器':'送入'+(train?'损失函数':'指标统计'),title==='灰度图'?'B × 1 × 64 × 64':'B × 64 × 64',kind);
      }
    }
    function objective(p) {
      const {text,grid,op,wire,region}=p;
      const sample=+state.pixel;
      const logits=[[2,.1],[.3,1.2],[1.1,.8],[.1,1.8]];
      const labels=[0,1,1,0];
      const values=logits.map((row,n)=>{
        const ex=row.map(v=>Math.exp(v-Math.max(...row))), prob=ex.map(x=>x/sum(ex));
        return {prob,loss:-Math.log(prob[labels[n]]),prediction:row[1]>row[0]?1:0};
      });
      region(14,12,1172,365,train?'从一个像素的 logits 到交叉熵':'从 logits 到二值掩码','2 × 2 分类切片 · 点击行选择像素');
      grid(49,105,logits,73,39,{kind:'q',active:sample,chooseRow:'pixel',caption:'背景 / 前景 logits'});
      wire([[195,183],[261,183]]);
      op(262,160,132,46,train?'softmax':'argmax','沿类别轴','op');
      wire([[394,183],[454,183]]);
      grid(455,105,values.map(v=>train?v.prob:[v.prediction]),train?74:148,39,{kind:'k',active:sample,chooseRow:'pixel',caption:train?'两类概率':'预测类别'});
      text(651,190,train?'取':'与','label');
      grid(692,105,labels.map(v=>[v]),79,39,{kind:'v',active:sample,chooseRow:'pixel',caption:'标签'});
      wire([[771,183],[823,183]]);
      op(824,160,127,46,train?'−log pᵧ':'分类计数','','op');
      wire([[951,183],[1001,183]]);
      const codes=values.map((v,k)=>v.prediction===labels[k]?v.prediction?'TP':'TN':v.prediction?'FP':'FN');
      grid(1002,105,values.map((v,k)=>[train?fixed(v.loss,5):codes[k]]),129,39,{kind:'merge',active:sample,chooseRow:'pixel',caption:train?'各像素损失':'混淆类别'});
      const value=values[sample];
      text(45,310,train?'−log('+fixed(value.prob[labels[sample]],6)+') = '+fixed(value.loss,6):'预测 '+value.prediction+'，标签 '+labels[sample]+' · '+codes[sample],'code','start');
      text(45,343,train?'切片均值 '+fixed(sum(values.map(v=>v.loss))/4,6)+'。完整训练时对整个批次的全部有效像素取均值。':'切片有 1 个 TP、1 个 FP、1 个 FN、1 个 TN。','small','start');
      region(14,393,1172,215,train?'一次有效更新与总预算':'全验证集合并计数','按固定配置核算');
      const chain=train?[['样本组批','800 / 8 = 100 批'],['反向传播','汇合跳连与池化梯度'],['Adam 更新','每批一次'],['五轮预算','500 步 · 4,000 对次']]:
        [['固定验证集','100 对'],['累加像素计数','Σ TP · Σ FP · Σ FN'],['合并后计算','TP / (TP + FP + FN)'],['切片演算','1 / 3 ≈ 0.333']];
      chain.forEach(([title,sub],index)=>{
        const x=43+283*index;
        if(index) wire([[x-61,503],[x-1,503]]);
        op(x,477,222,52,title,sub,index===3?'k':'base');
      });
      text(44,573,train?'单卡，每次更新 8 对，按无放回遍历计算计划轮次。':'切片为构造例子。整体验证指标取全量计数，分母为零时记为未定义。','small','start');
    }
    const pages={
      unet:[network,850,'L'+(index+1)+' · '+name,'点选上方任意一层，在下方查看内部计算、尺寸与参数量。通道数从 8 和 16 汇合为 24。'],
      kernel:[convolution,757,'输出 ('+(r+1)+', '+(c+1)+') · '+result[r][c],'高亮框对应原图内部窗口。更换目标后，九项乘积、行和、加偏置和 ReLU 输出一起更新。'],
      data:[data,782,train?'训练 · 800 对':'验证 · 100 对','从 960 对候选得到 900 对独立样本。同步几何变换保证同一像素的图像与标签对齐。'],
      objective:[objective,624,train?'像素监督 · 单卡 B8':'验证 · 前景 IoU','点选矩阵行复核一个像素的预测与标签。']
    };
    const [draw,height,position,caption]=pages[panel];
    return {draw,width:1200,height,position,caption,evidence};
  }
  function link(key,value) {
    if (key==='mode' && ['loss','predict'].includes(params.layer)) {
      return {layer:value==='train'?'loss':'predict'};
    }
    return key==='cell'?{rowAt:Math.floor(value/3),colAt:value%3}:{};
  }
  return {tabs,options,visible,page,link,notesTitle:'逐节点查阅',notes:s=>({view:'network',node:s.layer})};
}
