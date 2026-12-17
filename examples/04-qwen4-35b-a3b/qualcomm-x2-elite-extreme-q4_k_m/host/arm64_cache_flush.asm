    AREA |.text|, CODE, READONLY
    EXPORT fmh_arm64_dc_civac
fmh_arm64_dc_civac PROC
    ; x0 = ptr, x1 = len
    cbz x1, done
    add x1, x0, x1
    and x0, x0, #~63
loop
    dc civac, x0
    add x0, x0, #64
    cmp x0, x1
    b.lo loop
    dsb sy
done
    ret
    ENDP
    END
