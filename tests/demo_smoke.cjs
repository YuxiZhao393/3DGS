// Execute the actual demo JavaScript against real local data and an instrumented DOM.
// No browser/GPU rendering is claimed by this CPU check.
const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert');
const root=path.resolve(__dirname,'..');
const html=fs.readFileSync(path.join(root,'assets/demo/index.html'),'utf8');
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
let draws=0,fetches=0;const elements={};
function element(id){if(elements[id])return elements[id];const options=[];let selected=0;
 const value={clientWidth:500,clientHeight:340,options,textContent:'',className:'',appendChild(v){options.push(v);},
  get value(){return options[selected]?.value||'DL3DV-2';},set value(v){const i=options.findIndex(x=>x.value===v);if(i>=0)selected=i;},
  get selectedIndex(){return selected;},set selectedIndex(v){selected=v;},setPointerCapture(){},
  getContext(){return {scale(){},fillRect(...coordinates){assert(coordinates.every(Number.isFinite));draws++;}};}};
 elements[id]=value;return value;}
const context={console,Math,Error,JSON,Promise,window:{devicePixelRatio:1},document:{getElementById:element,createElement:()=>({})},
 fetch:async relative=>{fetches++;const file=path.resolve(root,'assets/demo',relative);assert(file.startsWith(root+path.sep));return {ok:fs.existsSync(file),json:async()=>JSON.parse(fs.readFileSync(file,'utf8'))};}};
async function main(){vm.createContext(context);await vm.runInContext(script,context);assert(!element('status').className.includes('error'),element('status').textContent);
 assert(element('left').options.length===12);for(const option of element('left').options){element('left').value=option.value;await element('left').onchange();}
 element('lc').onpointerdown({clientX:0,clientY:0,pointerId:1});element('lc').onpointermove({clientX:40,clientY:20});element('lc').onpointerup();
 element('lc').onwheel({deltaY:50,preventDefault(){}});element('reset').onclick();element('scene').onchange();
 for(const id of ['p1','p3','generation'])assert(fs.existsSync(path.resolve(root,'assets/demo',element(id).src)));
 console.log(JSON.stringify({passed:true,models:12,fetches,draw_calls:draws,browser_rendering_tested:false},null,2));}
main().catch(e=>{console.error(e);process.exit(1);});
