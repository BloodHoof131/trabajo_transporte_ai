"""Revisa la regla de similitud y reanuda el pipeline existente."""
from pathlib import Path
import argparse
import re
import subprocess
import sys
import shutil

ROOT = Path(__file__).resolve().parent
M = ROOT / 'modulo_2_seguridad_vial'
SCRIPT = M / 'src/preparar_particiones.py'
PART = M / 'datos/procesados/particiones.csv'
MARK = '# Regla revisada: coincidencia exacta o evidencia conjunta.'
RULE = '''similares = (
            (distancia_p == 0)
            | (distancia_e == 0)
            | ((distancia_p <= UMBRAL_PHASH) & (distancia_d <= UMBRAL_DHASH))
        )'''

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--semillas', type=int, default=30)
    ap.add_argument('--epocas', type=int, default=6)
    ap.add_argument('--solo-particion', action='store_true')
    args = ap.parse_args()
    txt = SCRIPT.read_text(encoding='utf-8')
    if MARK not in txt:
        pattern = r'similares\s*=\s*\(\s*\(distancia_p <= UMBRAL_PHASH\)\s*\|\s*\(distancia_d <= UMBRAL_DHASH\)\s*\|\s*\(distancia_e <= UMBRAL_PHASH\)\s*\)'
        revised, n = re.subn(pattern, MARK+'\n        '+RULE, txt)
        if n != 1:
            raise RuntimeError('No se encontro exactamente la regla original; no se modifico el archivo.')
        revised = revised.replace('pd.factorize(raices)[0]', 'pd.factorize(np.asarray(raices, dtype=np.int64))[0]')
        compile(revised, str(SCRIPT), 'exec')
        backup = SCRIPT.with_suffix('.py.bak')
        if not backup.exists(): shutil.copy2(SCRIPT, backup)
        SCRIPT.write_text(revised, encoding='utf-8')
    if PART.exists():
        backup = M / 'resultados/particiones/particiones_regla_original.csv'
        if not backup.exists(): shutil.copy2(PART, backup)
        PART.unlink()
    subprocess.run([sys.executable, str(SCRIPT)], cwd=ROOT, check=True)
    import pandas as pd
    d = pd.read_csv(PART)
    largest = d.groupby('grupo').size().max()
    counts = d.particion.value_counts(normalize=True)
    print('Grupo mayor:', largest, 'de', len(d), flush=True)
    if largest > len(d)*.25 or abs(counts['entrenamiento']-.7)>.1 or any(abs(counts[k]-.15)>.07 for k in ['validacion','prueba']):
        raise RuntimeError('La regla revisada aun produce grupos o particiones excesivos. No se iniciara el entrenamiento.')
    if not args.solo_particion:
        subprocess.run([sys.executable, str(ROOT/'ejecutar_seguridad_vial.py'), '--semillas', str(args.semillas), '--epocas', str(args.epocas)], cwd=ROOT, check=True)

if __name__ == '__main__': main()
