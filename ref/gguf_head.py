#!/usr/bin/env python3
# Usage: python3 ref/gguf_head.py <file.gguf or prefix of one>
# Prints GGUF metadata and tensor classes with sizes. Used for docs/PRIOR_ART.md.
import struct, sys, re, collections
# minimal GGUF v3 header reader (works on a truncated file prefix)
TYPES = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',29:'IQ1_M',30:'BF16',34:'TQ1_0',35:'TQ2_0',39:'MXFP4',40:'NVFP4',41:'Q1_0',42:'Q2_0',43:'F8_E4M3'}
# bytes per block, elements per block
BS = {'F32':(4,1),'F16':(2,1),'BF16':(2,1),'Q4_0':(18,32),'Q4_1':(20,32),'Q5_0':(22,32),'Q5_1':(24,32),'Q8_0':(34,32),'Q2_K':(84,256),'Q3_K':(110,256),'Q4_K':(144,256),'Q5_K':(176,256),'Q6_K':(210,256),'IQ2_XXS':(66,256),'IQ2_XS':(74,256),'IQ3_XXS':(98,256),'IQ1_S':(50,256),'IQ4_NL':(18,32),'IQ3_S':(110,256),'IQ2_S':(82,256),'IQ4_XS':(136,256),'IQ1_M':(56,256),'MXFP4':(17,32),'Q1_0':(18,128),'Q2_0':(18,64),'I32':(4,1)}
d = open(sys.argv[1],'rb').read(); o = 0
def rd(f):
    global o; v = struct.unpack_from('<'+f, d, o); o += struct.calcsize('<'+f); return v[0]
def rs():
    global o; n = rd('Q'); s = d[o:o+n].decode('utf-8','replace'); o += n; return s
SC = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def rv(t):
    if t in SC: return rd(SC[t])
    if t == 8: return rs()
    if t == 9:
        at = rd('I'); n = rd('Q'); return [rv(at) for _ in range(n)]
    raise ValueError(t)
magic = d[:4]; o = 4; ver = rd('I'); nt = rd('Q'); nkv = rd('Q')
print('version', ver, 'tensors', nt, 'kv', nkv)
for _ in range(nkv):
    k = rs(); t = rd('I'); v = rv(t)
    if isinstance(v, list) and len(v) > 16: v = 'array[%d] %s ...' % (len(v), v[:4])
    print('KV', k, '=', v)
cls = collections.OrderedDict()
for _ in range(nt):
    name = rs(); nd = rd('I'); shape = [rd('Q') for _ in range(nd)]; ty = TYPES.get(rd('I'), '?'); off = rd('Q')
    n = 1
    for s in shape: n *= s
    b, e = BS.get(ty, (0, 1)); size = n // e * b
    key = re.sub(r'blk\.\d+\.', 'blk.N.', name)
    c = cls.setdefault((key, ty, tuple(shape)), [0, 0]); c[0] += 1; c[1] += size
for (k, ty, sh), (cnt, sz) in cls.items():
    print('T %-40s %-8s %-28s x%-3d %10.1f MiB' % (k, ty, list(sh), cnt, sz / 2**20))
