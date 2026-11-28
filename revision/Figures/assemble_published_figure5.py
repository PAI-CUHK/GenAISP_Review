from pathlib import Path
import os
from PIL import Image, ImageOps, ImageDraw
ROOT = Path(os.environ.get("AIPATIENT_FULL_ROOT", "/Users/huiziyu/Dropbox/CUHK_Research/AIPatientReview/AIPatientReview_Server/LabelResults/Full"))
DIR = ROOT / "combined_automatic_manual_extractions/latest/Figures_Revised_7Excluded/Figure4_Evaluation_Effectiveness"
A = DIR / "fig4_panel_a_evaluation_design_evidence_profile.png"
B = DIR / "fig4_panel_b_outcome_measurement_heatmap.png"
def main():
    from composition_whitelist_guard import require_current_panels
    require_current_panels((A, B))
    missing=[str(x) for x in (A,B) if not x.exists()]
    if missing: raise FileNotFoundError("Generate the two Figure 5 panel scripts first: " + ", ".join(missing))
    a,b = (Image.open(x).convert("RGB") for x in (A,B))
    width=max(a.width,b.width)
    def fit(im): return im.resize((width,round(im.height*width/im.width)),Image.Resampling.LANCZOS)
    a,b=fit(a),fit(b); pad=90
    out=Image.new("RGB",(width+2*pad,a.height+b.height+3*pad),'white')
    out.paste(a,(pad,pad));out.paste(b,(pad,a.height+2*pad))
    DIR.mkdir(parents=True,exist_ok=True)
    name=DIR/'Figure5_Evaluation_Maturity_And_Measurement_Combined.png'
    out.save(name,dpi=(300,300))
    out.save(name.with_suffix(".pdf"),resolution=300.0)
    print("Saved:",name,"and",name.with_suffix(".pdf"))
if __name__=='__main__':main()
