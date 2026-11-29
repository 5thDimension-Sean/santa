import base64
OPS='+-*/'

def pack_tape(code):
    raw=bytearray()
    for op,a,b,d in code:
        raw.extend((OPS.index(op)|(a<<2)|(b<<8)|(d<<14)).to_bytes(3,'little'))
    return base64.b64encode(raw).decode('ascii')

def unpack_tape(text):
    raw=base64.b64decode(text,validate=True)
    if len(raw)%3:raise ValueError('Malformed packed tape')
    code=[]
    for i in range(0,len(raw),3):
        word=int.from_bytes(raw[i:i+3],'little')
        if word>>20:raise ValueError('Nonzero reserved tape bits')
        code.append([OPS[word&3],(word>>2)&63,(word>>8)&63,(word>>14)&63])
    return code
