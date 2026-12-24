#[path = "../sm90.rs"]
mod sm90;

const CODE: &str = "arch = sm_90a
/*0100*/ QGMMA.64x8x32.F32.E4M3.E4M3 R0, gdesc[UR4], gdesc[UR6], R0 ;
Function : _ZN6hopper15quarter_productILi8EEEv
/*0102*/ UTMALDG.4D [UR8], [UR12] ;
/*00f1*/ ACQBULK ;
/*0101*/ UTMALDG.3D [UR8], [UR12] ;
/*0103*/ QGMMA.64x32x32.F32.E4M3.E4M3 R0, gdesc[UR4], gdesc[UR6], R0 ;
Function : _ZN6hopper15quarter_productILi16EEEv
/*0105*/ UTMALDG.4D [UR8], [UR12] ;
/*00f4*/ ACQBULK ;
/*0104*/ UTMALDG.3D [UR8], [UR12] ;
/*0110*/ QGMMA.64x64x32.F32.E4M3.E4M3 R0, gdesc[UR4], gdesc[UR6], R0 ;
Function : _ZN6hopper15quarter_productILi32EEEv
/*01c0*/ UTMALDG.4D [UR8], [UR12] ;
/*01c1*/ ACQBULK ;
/*01c2*/ UTMALDG.3D [UR8], [UR12] ;
/*0118*/ QGMMA.64x128x32.F32.E4M3.E4M3 R0, gdesc[UR4], gdesc[UR6], R0 ;
/*0120*/ F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R1, R2, R3, RZ ;
/*0130*/ HMMA.16816.F32.BF16 R4, R8, R12, R4 ;
/*0138*/ HGMMA.64x64x16.F32.BF16 R24, R56, gdesc[UR4], RZ, !UPT ;
Function : _ZN6hopper8contract
/*0139*/ HGMMA.64x136x16.F32.BF16 R20, gdesc[UR4], gdesc[UR6], R20 ;
/*013a*/ UTMALDG.2D [UR8], [UR12] ;
Function : _ZN6hopper7experts6expand
/*013b*/ QGMMA.64x96x32.F32.E4M3.E4M3 R0, gdesc[UR4], gdesc[UR6], R0 ;
/*013c*/ UTMALDG.2D [UR8], [UR12] ;
/*0140*/ LDGSTS.E.BYPASS.128 [R5], desc[UR6][R20.64] ;
Function : _ZN4hc808mix_rowsILi256ELb0EEE
/*0148*/ STG.E.EF.128 desc[UR6][R26.64], R4 ;
/*0150*/ STG.E.64 desc[UR6][R22.64], R8 ;
Function : _ZN4hc804downILb0EEEv
/*0156*/ ACQBULK ;
/*0158*/ PREEXIT ;
Function : _ZN4hc804downILb1EEEv
/*0160*/ PREEXIT ;
Function : _ZN4hc804joinE
/*0168*/ ACQBULK ;
/*0170*/ PREEXIT ;
Function : _ZN4hc802upILb0ELb0ELb1EEEv
/*0178*/ ACQBULK ;
Function : _ZN4hc802upILb1ELb0ELb1EEEv
/*0180*/ ACQBULK ;
Function : _ZN6hopper13slice_productILi8E
/*0190*/ LDGSTS.E.BYPASS.128 ;
/*0191*/ ACQBULK ;
/*0192*/ LDGSTS.E.BYPASS.128 ;
Function : _ZN6hopper13slice_productILi16E
/*0193*/ LDGSTS.E.BYPASS.128 ;
/*0194*/ ACQBULK ;
/*0195*/ LDGSTS.E.BYPASS.128 ;
Function : _ZN6hopper13slice_productILi32E
/*0196*/ LDGSTS.E.BYPASS.128 ;
/*0197*/ ACQBULK ;
/*0198*/ LDGSTS.E.BYPASS.128 ;
Function : _ZN6hopper13slice_productILi48E
/*01d0*/ LDGSTS.E.BYPASS.128 ;
/*01d1*/ ACQBULK ;
/*01d2*/ LDGSTS.E.BYPASS.128 ;
/*01d3*/ QGMMA.64x96x32.F32.E4M3.E4M3 R0, gdesc[UR4], gdesc[UR6], R0 ;
Function : _ZN6hopper13slice_productILi64E
/*01d4*/ LDGSTS.E.BYPASS.128 ;
/*01d5*/ ACQBULK ;
/*01d6*/ LDGSTS.E.BYPASS.128 ;
/*01d7*/ QGMMA.64x128x32.F32.E4M3.E4M3 R0, gdesc[UR4], gdesc[UR6], R0 ;
Function : _ZN6hopper9quant_vecILi2E
/*01a0*/ PREEXIT ;
Function : _ZN6hopper9quant_vecILi4E
/*01a1*/ PREEXIT ;
Function : _ZN6hopper10gate_quantE
/*01a2*/ PREEXIT ;
Function : _ZN4hc8010side_quantILb0ELi1E
/*01a3*/ PREEXIT ;
Function : _ZN4hc8010side_quantILb1ELi1E
/*01a4*/ PREEXIT ;
Function : _ZN4hc8010side_quantILb1ELi2E
/*01a5*/ PREEXIT ;
Function : _ZN6hopper7experts7groupedILb1ELi8EEE
/*01b0*/ PREEXIT ;
Function : _ZN6hopper7experts7groupedILb1ELi16EEE
/*01b1*/ PREEXIT ;
Function : _ZN6hopper9quant_vecILi1ELb1EEE
/*01b2*/ ACQBULK ;
/*01b3*/ PREEXIT ;
Function : _ZN6hopper7experts7groupedILb0ELi8EEE
/*01b4*/ ACQBULK ;
Function : _ZN6hopper7experts7groupedILb0ELi16EEE
/*01b5*/ ACQBULK ;
Function : _ZN4hc804normILb0ELb0ELi0ELb0EEEv
/*01f0*/ PREEXIT ;
Function : _ZN4hc804normILb1ELb0ELi0ELb0EEEv
/*01f1*/ PREEXIT ;
Function : _ZN4hc804normILb1ELb0ELi1ELb0EEEv
/*01f2*/ PREEXIT ;";
const REPORT: &str = "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads";

#[test]
fn requires_native_fp8_for_both_large_and_small_expert_tiles() {
    sm90::verify(CODE, REPORT).unwrap();
    for name in [
        "sm_90a",
        "64x8x32",
        "64x64x32",
        "64x128x32",
        "E4M3",
        "BF16",
        "HGMMA.",
        "UTMALDG.",
        "LDGSTS.",
        "F2FP.",
    ] {
        assert!(
            sm90::verify(&CODE.replace(name, "absent"), REPORT).is_err(),
            "{name}"
        );
    }
}

#[test]
fn rejects_local_memory_even_in_predicated_code_and_reports_failures() {
    for op in ["LDL", "STL.128", "LDL.64", "STL"] {
        let code = format!("{CODE}\n/*ffa0*/ @!P2 {op} R4, [R1+0x50] ;");
        assert!(sm90::verify(&code, REPORT).is_err());
    }
    for report in [
        "",
        "0 bytes spill stores",
        "16 bytes spill loads, 0 bytes spill stores",
        "4 bytes spill stores, 0 bytes spill loads",
    ] {
        assert!(sm90::verify(CODE, report).is_err());
    }
    assert!(sm90::verify(&format!("{CODE}\narch = sm_80"), REPORT).is_err());
}

#[test]
fn requires_two_dimensional_tensor_loads_inside_the_expert_product() {
    let split = CODE.replace("/*013c*/", "Function : dense\n/*013c*/");
    assert!(sm90::verify(&split, REPORT).is_err());
    let dense = CODE.replace("hopper7experts", "hopper7project");
    assert!(sm90::verify(&dense, REPORT).is_err());
    assert!(sm90::verify(&CODE.replace("QGMMA.64x96", "HMMA.64x96"), REPORT).is_err());
}

#[test]
fn requires_tensor_loads_inside_long_prompt_compression() {
    let split = CODE.replace("/*013a*/", "Function : dense\n/*013a*/");
    assert!(sm90::verify(&split, REPORT).is_err());
    assert!(sm90::verify(&CODE.replace("hopper8contract", "hopper5other"), REPORT).is_err());
    assert!(sm90::verify(&CODE.replace("64x136x16", "64x8x16"), REPORT).is_err());
}

#[test]
fn requires_both_tensor_loads_in_each_four_part_product() {
    for marker in ["/*0102*/", "/*0103*/", "/*0105*/", "/*0110*/"] {
        let split = CODE.replace(marker, &format!("Function : other\n{marker}"));
        assert!(sm90::verify(&split, REPORT).is_err(), "{marker}");
    }
    for name in [
        "UTMALDG.4D",
        "UTMALDG.3D",
        "hopper15quarter_product",
        "64x32x32",
    ] {
        assert!(
            sm90::verify(&CODE.replace(name, "absent"), REPORT).is_err(),
            "{name}"
        );
    }
}

#[test]
fn full_hopper_mixer_streams_float_outputs_and_retains_the_packed_copy() {
    for marker in ["STG.E.EF.128", "STG.E.64", "mix_rowsILi256ELb0E"] {
        assert!(sm90::verify(&CODE.replace(marker, "STG.E.128"), REPORT).is_err());
    }
    let split = CODE.replace("/*0148*/", "Function : elsewhere\n/*0148*/");
    assert!(sm90::verify(&split, REPORT).is_err());
}

#[test]
fn hopper_waits_before_reading_dependent_results() {
    for marker in [
        "/*0156*/", "/*01f0*/", "/*01f1*/", "/*01f2*/", "/*0158*/", "/*0160*/", "/*0168*/",
        "/*0170*/", "/*0178*/", "/*0180*/",
    ] {
        let split = CODE.replace(marker, &format!("Function : unrelated\n{marker}"));
        assert!(sm90::verify(&split, REPORT).is_err(), "{marker}");
    }
    let reversed = CODE.replace("ACQBULK ;\n/*0170*/ PREEXIT", "PREEXIT ;\n/*0170*/ ACQBULK");
    assert!(sm90::verify(&reversed, REPORT).is_err());
}

#[test]
fn rejects_early_projection_reads() {
    for marker in [
        "00f1", "00f4", "0190", "0191", "0192", "0193", "0194", "0195", "0196", "0197", "0198",
        "01c0", "01c1", "01c2", "0118", "01d0", "01d1", "01d2", "01d3", "01d4", "01d5", "01d6",
        "01d7", "01a0", "01a1", "01a2", "01a3", "01a4", "01a5",
    ] {
        let tag = format!("/*{marker}*/");
        let lines = CODE.lines().filter(|line| !line.starts_with(&tag));
        assert!(
            sm90::verify(&lines.collect::<Vec<_>>().join("\n"), REPORT).is_err(),
            "{marker}"
        );
    }
    let early = CODE.replace("/*00f1*/", "/*0001*/ UTMALDG.3D ;\n/*00f1*/");
    assert!(sm90::verify(&early, REPORT).is_err());
    let late = CODE.replace(
        "/*0102*/ UTMALDG.4D [UR8], [UR12] ;\n/*00f1*/ ACQBULK ;",
        "/*00f1*/ ACQBULK ;\n/*0102*/ UTMALDG.4D [UR8], [UR12] ;",
    );
    assert!(sm90::verify(&late, REPORT).is_err());
}

#[test]
fn expert_projections_wait_for_the_preceding_stage() {
    for marker in ["01b0", "01b1", "01b2", "01b3", "01b4", "01b5"] {
        let tag = format!("/*{marker}*/");
        let code = CODE.replace(
            &tag,
            &format!(
                "Function : unrelated
{tag}"
            ),
        );
        assert!(sm90::verify(&code, REPORT).is_err(), "{marker}");
    }
    let reversed = CODE.replace(
        "ACQBULK ;
/*01b3*/ PREEXIT",
        "PREEXIT ;
/*01b3*/ ACQBULK",
    );
    assert!(sm90::verify(&reversed, REPORT).is_err());
}
