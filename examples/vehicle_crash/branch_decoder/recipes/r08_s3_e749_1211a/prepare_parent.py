from pathlib import Path
import argparse,json,os
from verify_early_parent import verify
from verify_handoff import verify as standard_verify
SOURCE = Path(__file__).resolve().parents[2] / "runs/hypertrain/r08-v2-all-1209a"
def link(output, source):
    if output.is_symlink() and output.resolve() == source.resolve():
        return
    output.symlink_to(source.resolve(strict=True))
def prepare(out, vehicle):
    if not out.is_dir() or (out/"joint").exists():
        raise RuntimeError("Expected fresh Stage3 run root")
    (out/"trajectory").mkdir(exist_ok=True)
    (out/"verification").mkdir(exist_ok=True)
    link(out/"spatial", SOURCE/"spatial")
    link(out/"latent_statistics.pt", SOURCE/"latent_statistics.pt")
    for name in ("config.json","parent_checkpoint.json"):
        link(out/"trajectory"/name,SOURCE/"trajectory"/name)
    link(out/"trajectory/best.pt", SOURCE/"trajectory/stage3_parent_epoch749.pt")
    for phase in ("statistics","spatial"):
        link(out/f"verification/handoff_{phase}.json",SOURCE/f"verification/handoff_{phase}.json")
    for phase in ("spatial","statistics"):
        standard_verify(vehicle,out,phase,16,8)
    report=verify(vehicle,out,"trajectory",16,8)
    target=out/"verification/handoff_early_trajectory.json"
    temp=target.with_suffix(".tmp")
    temp.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    os.replace(temp,target)
    print(json.dumps(report,allow_nan=False),flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("vehicle",type=Path)
    args=parser.parse_args()
    prepare(args.out.resolve(),args.vehicle.resolve())
