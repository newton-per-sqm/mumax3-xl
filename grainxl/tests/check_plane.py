"""Check the GPU integration output against direct CPU sums at several pixels."""
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import grainxl as gx

folder = Path(sys.argv[1])
m, cell = gx.read_mfull(folder/"Mfull.ovf")
header, payload = (folder/"B_above_10nm.ovf").read_bytes().split(b"# Begin: Data Binary 4\n",1)
assert b"# znodes: 1\n" in header and b"# valueunits: T T T" in header
b = np.frombuffer(payload, "<f4", count=32*16*3, offset=4).reshape(16,32,3)
for j,i in [(0,0),(7,16),(15,21),(11,4)]:
    p = [(i-15.5)*cell[0],(j-7.5)*cell[1],11e-9]
    np.testing.assert_allclose(b[j,i],gx.point(m,cell,p),atol=2e-8,rtol=2e-6)
print("Plane and point output agree")
