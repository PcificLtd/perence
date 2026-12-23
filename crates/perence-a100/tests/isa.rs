#[path = "../sm80.rs"]
mod sm80;

const ISA: &str = "arch = sm_80
/*0010*/ IMMA.16832.S8.S8 R8, R16.ROW, R42.COL, R8 ;
/*0020*/ IDP.4A.S8.S8 R1, R2, R3, R4 ;
/*0030*/ HMMA.16816.F32.BF16 R8, R16, R42, R8 ;
/*0040*/ LDGSTS.E.BYPASS.128 [R1], [R2.64] ;";
const REPORT: &str = "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads";

#[test]
fn requires_native_signed_tensor_math_vector_dots_and_pipelined_copies() {
    sm80::verify(ISA, REPORT).unwrap();
    for word in ["sm_80", "IMMA.", "IDP.", "BF16", "LDGSTS."] {
        assert!(
            sm80::verify(&ISA.replace(word, ""), REPORT).is_err(),
            "{word}"
        );
    }
    assert!(sm80::verify(&format!("{ISA}\narch = sm_90"), REPORT).is_err());
    assert!(sm80::verify(&ISA.replace("S8", "U8"), REPORT).is_err());
}

#[test]
fn rejects_local_loads_stores_and_spills_even_if_predicated() {
    for op in ["LDL", "STL", "LDL.64", "STL.128"] {
        let code = format!("{ISA}\n/*1010*/ @!P1 {op} R4, [R1+0x4] ;");
        assert!(sm80::verify(&code, REPORT).is_err(), "{op}");
    }
    for kind in ["loads", "stores"] {
        let report = format!("{REPORT}\n0 bytes stack frame, 12 bytes spill {kind}");
        assert!(sm80::verify(ISA, &report).is_err());
    }
    assert!(sm80::verify(ISA, "").is_err());
}
