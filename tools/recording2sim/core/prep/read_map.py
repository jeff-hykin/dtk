import os
# The final corrected global map (lite_record_1797563727.pc2.lcm, identical to the last /global_map) -> TMP/map_odom.npy
# + map_points.npz. LCM PointCloud2 layout: fingerprint, fields_length, data_length, header, height, width, fields...
import sys, struct, numpy as np
TMP=sys.argv[1]; OUT=os.environ['SIM_BUILD']
b=open(os.environ['RECORDING'][:-len('.mcap')]+'.pc2.lcm','rb').read()
o=8; nf,dl=struct.unpack('>ii',b[o:o+8]); o+=8; o+=12
n=struct.unpack('>i',b[o:o+4])[0]; o+=4; frame=b[o:o+n-1].decode(); o+=n; o+=8
for i in range(nf):
    n=struct.unpack('>i',b[o:o+4])[0]; o+=4+n+9
o+=1; ps=struct.unpack('>i',b[o:o+4])[0]; o+=8
pts=np.frombuffer(b[o:o+dl],dtype='<f4').reshape(-1,ps//4)[:,:3].copy()
assert frame=='odom'
np.save(TMP+'/map_odom.npy',pts)
np.savez_compressed(OUT+'/map_points.npz',xyz=pts,frame='odom',voxel_size=np.float32(0.04),source='lite_record_1797563727.pc2.lcm == last /global_map message (identical, frame odom, x/y/z only: no intensity)')
print(frame, pts.shape)
