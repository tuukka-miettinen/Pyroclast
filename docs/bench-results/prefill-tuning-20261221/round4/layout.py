# Cross-check the 32-column tile against the layout produced by pack2.
# For each output cell compare its packed byte, nibble and scale index.
cells=0
for r0 in range(0,768,256):
    for k0 in range(0,4096,32):
        seen=set()
        for lane in range(128):
            cg,block,at=lane//16%4,lane//64,lane%16*4
            piece=r0//128+block
            c0=k0+cg*8
            for i in range(8):
                r=block*128+at+i%4+(i//4)*64
                for c in range(8):
                    col=c0+c
                    row=r+r0
                    cell=(r,col-k0)
                    assert 0<=r<256 and 0<=col-k0<32 and cell not in seen
                    seen.add(cell)
                    byte=piece*4096*64+col*64+at+i%4
                    nibble=i//4
                    scale=piece*4096+(c0//32)*128+at*2+(i%4//2)*4+i%2+i//4*2
                    assert byte==(row//128*4096+col)*64+row%64
                    assert nibble==row%128//64
                    assert scale==row//128*4096+(col//32)*128+(row%64//2)*4+row%2+row%128//64*2
        assert len(seen)==256*32
        cells+=len(seen)
print("All",cells,"packed weight locations, nibbles and scale indices match pack2.")
