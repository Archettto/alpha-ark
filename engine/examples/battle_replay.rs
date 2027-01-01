use serde_json::{Value,json};
use std::{rc::Rc,io::{self,BufRead}};
use stronghold_rs::sim::{Battle,defs::SimData};
fn main() {
 let data=Rc::new(SimData::load(&std::env::args().nth(1).unwrap()));
 for line in io::stdin().lock().lines() {
  let q:Value=serde_json::from_str(&line.unwrap()).unwrap();
  let mut spec=q["spec"].clone();
  let mut rows=Vec::new();
  let mut types=std::collections::BTreeMap::<String,u32>::new();
  for s in q["seeds"].as_array().unwrap(){
   let seed=u32::try_from(s.as_u64().unwrap()).unwrap();
   spec["seed"]=json!(seed);
   let mut b=Battle::new(data.clone(), &spec,seed,"n:ai_0");
   for _ in 0..((3700.0/b.dt).ceil() as usize) { if b.finished {break;} b.step(); }
   assert!(b.finished && b.error_count==0,"{:?} {:?} {:?}",q["i"],s,b.errors);
   let pp=&b.result.as_ref().unwrap()["perPlayer"]["ai_0"];
   let mut leaked=0;let mut tokens=0;
   for e in pp["leaked"].as_array().unwrap() {
    if e["counted"]==false {continue;}
    leaked+=1;
    if e["isToken"]==true {tokens+=1;}
    *types.entry(e["enemyKey"].as_str().unwrap().to_owned()).or_default()+=1;
   }
   rows.push(json!([seed,pp["killedInTotal"],pp["killed"],leaked,tokens,pp["total"]]));
  }
  println!("{}",json!({"i":q["i"],"seedRows":rows,"types":types}));
 }
}
