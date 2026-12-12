# kaggle_breast2 - Kaggle GPU jobs for the breast paper (Hinglish steps)

GPU hours (andaza, smoke test pe naapna hai): ResQ BreakHis ~8h, BI ~0.5h, fine-tuning (Va+Va+c, 2 backbones) ~10-14h. Free quota ~30 GPU h/week -> 2 hafte mein baantna.

## Ek baar setup
1. kaggle.com -> login. Phone verify karo (GPU ke liye zaroori).
2. **Dataset 1 (BreakHis)**: Create -> New Dataset -> `BreaKHis_v1` folder upload (andar `histology_slides/breast/...`). Naam: `breakhis`.
3. **Dataset 2 (BI)**: New Dataset -> folder `Bioimaging2015` upload (andar `train/` aur `test/`). Naam: `bioimaging2015`.
4. **Dataset 3 (code)**: New Dataset -> `kaggle_breast2.zip` upload (is folder ki 6 files: breast2.py, quantum_fast.py, test_fast_quantum.py, 2 split CSV, ye md). Naam: `breast2code`.
5. New Notebook -> right panel: Add Input -> teeno datasets add karo. Settings: Accelerator = **GPU T4 x2** (ya P100), Internet = **ON**, Persistence = Files only.

## Notebook cells (har job alag cell; session 12h limit se pehle save hota hai, dobara chalao to skip karta hai)
Cell 0 (path dekho):
```
!ls /kaggle/input; !cp -r /kaggle/input/breast2code /kaggle/working/code; %cd /kaggle/working/code
```
Cell 1 (smoke test, ~15 min; pehle ye, FAIL aaye to aage mat badho):
```
!pip -q install qiskit qiskit-aer
!python test_fast_quantum.py            # last line PASS honi chahiye
BH="/kaggle/input/breakhis"; BI="/kaggle/input/bioimaging2015"
!python breast2.py --task resq_quantum --dataset breakhis --data_root $BH --quick --seeds 0 --mags 100X
!python breast2.py --task ft --backbone densenet121 --aug strong --dataset bi --data_root $BI --quick --seeds 0
```
(`$BH` Jupyter mein `!` ke saath chalta hai; agar nahi to poora path likho.) Output me "DONE ... test acc" dikhna chahiye. Epoch time (sec) note karo aur mujhe batao.

Cell 2 - ResQ same-split (ye 4 jobs alag-alag sessions mein bhi chala sakte ho):
```
!python breast2.py --task resq_classical --dataset bi       --data_root $BI
!python breast2.py --task resq_quantum   --dataset bi       --data_root $BI
!python breast2.py --task resq_classical --dataset breakhis --data_root $BH
!python breast2.py --task resq_quantum   --dataset breakhis --data_root $BH
```
Cell 3 - RFRKM fine-tuning (features save hote hain; har combination alag run):
```
for aug in base strong:
  for bb in resnet50 densenet121:
    !python breast2.py --task ft --dataset bi       --backbone {bb} --aug {aug} --data_root $BI
    !python breast2.py --task ft --dataset breakhis --backbone {bb} --aug {aug} --data_root $BH
```
(Jupyter mein loop ke liye `import subprocess` use karo ya 8 lines alag likho.)

## Output download
Notebook ke baad: Save Version -> "Save & Run All" (Commit) ya session chalte hue Output panel se `/kaggle/working/results_breast2/` ko zip karke download karo
(`!zip -r out.zip results_breast2`). Is zip ko apne PC pe `rfrkm_medical\results\breast2_kaggle\` (CSV files) aur `rfrkm_medical\features\breast2\feats\` (feats/ folder ki .npz files) mein rakho. Phir mujhe batao.
