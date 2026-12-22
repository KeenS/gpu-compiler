use gpu_compiler::driver::compile;
use gpu_compiler::error::Span;
use gpu_compiler::lexer::{cpu_modes, lex_cpu};
use gpu_compiler::ty::{self, KIND_BOOL, KIND_INT, Pool};

fn typed(cpu: bool, src: &str) -> Result<Vec<(String, String)>, String> {
    let compiled = compile("<test>", src, cpu, false).map_err(|err| err.render("<test>", src))?;
    Ok(compiled
        .bindings
        .into_iter()
        .map(|b| (b.name, b.ty))
        .collect())
}

fn ran(cpu: bool, src: &str) -> Result<(String, Vec<(String, String, String)>), String> {
    let compiled = compile("<test>", src, cpu, true).map_err(|err| err.render("<test>", src))?;
    let rows = compiled
        .bindings
        .iter()
        .zip(&compiled.values)
        .map(|(b, v)| (b.name.clone(), v.clone(), b.ty.clone()))
        .collect();
    Ok((compiled.output, rows))
}

fn types_of(src: &str) -> Vec<(String, String)> {
    typed(true, src).unwrap_or_else(|err| panic!("{err}"))
}

fn must_fail(src: &str) -> String {
    compile("<test>", src, true, false)
        .err()
        .unwrap_or_else(|| panic!("expected a type error in {src}"))
        .message
}

#[test]
fn identity_is_polymorphic() {
    assert_eq!(
        types_of("fun id x = x"),
        vec![("id".into(), "'a -> 'a".into())]
    );
}

#[test]
fn value_restriction_rejects_a_second_use() {
    let src = "\
val id = (fn x => x) (fn y => y)
val a = id 1
val b = id true
";
    let message = must_fail(src);
    assert!(message.contains("cannot unify"), "{message}");
}

#[test]
fn let_polymorphism_keeps_the_argument_general() {
    let src = "fun test x = let fun id y = y in (id x, id 1) end";
    assert_eq!(
        types_of(src),
        vec![("test".into(), "'a -> 'a * int".into())]
    );
}

#[test]
fn occurs_check_rejects_self_application() {
    let message = must_fail("val bad = fn f => f f");
    assert!(message.contains("occurs"), "{message}");
    let message = must_fail("fun f x = f");
    assert!(message.contains("occurs"), "{message}");
}

#[test]
fn overload_defaults_to_int_unless_annotated() {
    assert_eq!(
        types_of("fun plus x y = x + y"),
        vec![("plus".into(), "int -> int -> int".into())]
    );
    assert_eq!(
        types_of("fun plusr (x : real) y = x + y"),
        vec![("plusr".into(), "real -> real -> real".into())]
    );
}

#[test]
fn equality_is_an_equality_type() {
    assert_eq!(
        types_of("fun eq x y = x = y"),
        vec![("eq".into(), "''a -> ''a -> bool".into())]
    );
    assert!(must_fail("val bad = 1.0 = 1.0").contains("real"));
    assert!(must_fail("val bad = (fn x => x) = (fn y => y)").contains("function"));
}

#[test]
fn datatypes_and_equality() {
    let src = "\
datatype 'a option = NONE | SOME of 'a
val n = NONE
val s = SOME 1
datatype ''a eqbox = Box of ''a
val bad = Box (fn x => x)
";
    // The last binding is a use of ''a at a function, which is rejected.
    let message = compile("<test>", src, true, false).unwrap_err().message;
    assert!(
        message.contains("equality") || message.contains("function"),
        "{message}"
    );

    let src = "\
datatype 'a option = NONE | SOME of 'a
val n = NONE
val s = SOME 1
";
    assert_eq!(
        types_of(src),
        vec![
            ("n".into(), "'a option".into()),
            ("s".into(), "int option".into()),
        ]
    );
}

#[test]
fn mutual_recursion_and_arithmetic() {
    let src = "\
fun even n = if n = 0 then true else odd (n - 1)
and odd n = if n = 0 then false else even (n - 1)
";
    assert_eq!(
        types_of(src),
        vec![
            ("even".into(), "int -> bool".into()),
            ("odd".into(), "int -> bool".into()),
        ]
    );
}

#[test]
fn map_has_the_usual_type() {
    let src = "\
fun map f nil = nil
  | map f (h :: t) = f h :: map f t
";
    assert_eq!(
        types_of(src),
        vec![("map".into(), "('a -> 'b) -> 'a list -> 'b list".into())]
    );
}

#[test]
fn cpu_evaluates_fact_divmod_and_print() {
    let src = "\
fun fact n = if n = 0 then 1 else n * fact (n - 1)
val answer = fact 6
val q = ~5 div 2
val r = ~5 mod 2
val q2 = 5 div ~2
val r2 = ~5 mod ~2
val u = print \"hi\\n\"
";
    let (output, rows) = ran(true, src).unwrap();
    assert_eq!(output, "hi\n");
    let by_name: std::collections::HashMap<_, _> = rows
        .iter()
        .map(|(n, v, t)| (n.as_str(), (v.as_str(), t.as_str())))
        .collect();
    assert_eq!(by_name["answer"], ("720", "int"));
    assert_eq!(by_name["q"], ("~3", "int"));
    assert_eq!(by_name["r"], ("1", "int"));
    assert_eq!(by_name["q2"], ("~3", "int"));
    assert_eq!(by_name["r2"], ("~1", "int"));
    assert_eq!(by_name["u"], ("()", "unit"));
}

#[test]
fn demo_matches_on_cpu_and_gpu() {
    let src = include_str!("../examples/demo.sml");
    let cpu = ran(true, src).unwrap();
    let gpu = ran(false, src).unwrap();
    assert_eq!(cpu.0, gpu.0);
    assert_eq!(cpu.1, gpu.1);
    let by_name: std::collections::HashMap<_, _> = gpu
        .1
        .iter()
        .map(|(n, v, t)| (n.as_str(), (v.as_str(), t.as_str())))
        .collect();
    assert_eq!(by_name["id"], ("fn", "'a -> 'a"));
    assert_eq!(by_name["fact"], ("fn", "int -> int"));
    assert_eq!(by_name["map"], ("fn", "('a -> 'b) -> 'a list -> 'b list"));
    assert_eq!(by_name["nums"], ("[2, 3, 4]", "int list"));
    assert_eq!(by_name["answer"], ("720", "int"));
    assert_eq!(by_name["tagged"], ("SOME 720", "int option"));
}

#[test]
fn gpu_lexer_modes_match_across_chunk_boundaries() {
    let mut src = "a".repeat(127);
    src.push_str("(* hidden *) \"a\\   \\b\" #\"\\n\" 1 (* (* x *) *) + ~42");
    let cpu = cpu_modes(&src);
    let gpu = gpu_compiler::gpu::lex_modes(&src).expect("gpu lex");
    assert_eq!(gpu, cpu);
    let tokens = gpu_compiler::lexer::tokenize(&src, &gpu).unwrap();
    assert_eq!(tokens, lex_cpu(&src).unwrap());
}

#[test]
fn gpu_and_cpu_agree_on_a_generated_mutual_group() {
    let mut src = String::from("fun ");
    for i in 0..24 {
        if i > 0 {
            src.push_str("\nand ");
        }
        if i + 1 == 24 {
            src.push_str(&format!("f{i} x = x"));
        } else {
            src.push_str(&format!("f{i} x = f{} (x)", i + 1));
        }
    }
    assert_eq!(typed(true, &src).unwrap(), typed(false, &src).unwrap());
    assert!(
        typed(true, &src)
            .unwrap()
            .iter()
            .all(|(_, ty)| ty == "'a -> 'a")
    );
}

#[test]
fn gpu_union_find_matches_a_constructor_chain() {
    let mut pool = Pool::default();
    let span = Span::EMPTY;
    let mut vars = Vec::new();
    for _ in 0..32 {
        vars.push(pool.var(span));
    }
    let int_node = pool.ctor(KIND_INT, 0, &[], span);
    let bool_node = pool.ctor(KIND_BOOL, 0, &[], span);
    for i in 0..31 {
        pool.eq(vars[i], vars[i + 1], span);
    }
    pool.eq(vars[10], int_node, span);
    let left = pool.tuple(&[vars[0], bool_node], span);
    let right = pool.tuple(&[vars[20], vars[3]], span);
    // vars[3] is in the int chain, so this tuple equation must fail.
    pool.eq(left, right, span);
    assert!(ty::unify_cpu(&pool).is_err());
    assert!(matches!(
        gpu_compiler::gpu::unify(&pool),
        Err(gpu_compiler::gpu::GpuFail::Unify(ty::UnifyFail::Mismatch { .. }))
    ));

    let mut pool = Pool::default();
    let mut vars = Vec::new();
    for _ in 0..16 {
        vars.push(pool.var(span));
    }
    let int_node = pool.ctor(KIND_INT, 0, &[], span);
    let bool_node = pool.ctor(KIND_BOOL, 0, &[], span);
    for i in 0..15 {
        pool.eq(vars[i], vars[i + 1], span);
    }
    pool.eq(vars[4], int_node, span);
    let elem = pool.var(span);
    pool.eq(elem, bool_node, span);
    let list_a = pool.ctor(ty::KIND_LIST, 0, &[vars[0]], span);
    let list_b = pool.ctor(ty::KIND_LIST, 0, &[int_node], span);
    pool.eq(list_a, list_b, span);
    let pair = pool.tuple(&[elem, vars[15]], span);
    let cpu = ty::unify_cpu(&pool).unwrap();
    let gpu = gpu_compiler::gpu::unify(&pool).unwrap();
    for i in 0..pool.nodes.len() {
        let a = ty::zonk(&pool, &cpu, i as u32).unwrap();
        let b = ty::zonk(&pool, &gpu.subst, i as u32).unwrap();
        assert_eq!(a, b, "node {i}");
    }
    assert!(matches!(
        ty::zonk(&pool, &gpu.subst, pair).unwrap(),
        ty::ZType::Tuple(_)
    ));
}

#[test]
fn cli_runs_the_demo() {
    let demo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/demo.sml");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_gpu-compiler"))
        .arg("run")
        .arg(&demo)
        .output()
        .expect("run demo");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{stderr}\n{stdout}");
    assert!(stdout.contains("val answer = 720 : int"), "{stdout}");
    assert!(
        stdout.contains("val nums = [2, 3, 4] : int list"),
        "{stdout}"
    );
    assert!(stderr.contains("infer: gpu"), "{stderr}");
    assert!(stderr.contains("opt: gpu"), "{stderr}");
}

fn parsed(src: &str) -> gpu_compiler::ast::Program {
    let modes = cpu_modes(src);
    let tokens = gpu_compiler::lexer::tokenize(src, &modes).unwrap();
    gpu_compiler::parser::Parser::parse(tokens).unwrap()
}

fn value_of(src: &str, name: &str) -> (String, String) {
    let (output, rows) = ran(true, src).unwrap();
    assert!(output.is_empty() || name == "shown");
    let row = rows
        .iter()
        .find(|(n, _, _)| n == name)
        .unwrap_or_else(|| panic!("no {name} in {rows:?}"));
    (row.1.clone(), row.2.clone())
}

#[test]
fn closure_captures_only_its_free_names() {
    let src = "fun add n = fn x => n + x\nval inc = add 1\nval r = inc 41\n";
    assert_eq!(value_of(src, "r"), ("42".into(), "int".into()));
    let (_prog, _stats, free) = gpu_compiler::opt::optimize(&parsed(src), true).unwrap();
    let caps: Vec<_> = free.lambdas.values().cloned().collect();
    assert_eq!(caps, vec![vec!["n".to_string()]]);
}

#[test]
fn folds_zero_and_drops_the_dead_tuple() {
    let src = "fun f x = let val p = (x, x) val q = x + 0 in q end\nval r = f 5\n";
    assert_eq!(value_of(src, "r"), ("5".into(), "int".into()));
    let (_prog, stats, _) = gpu_compiler::opt::optimize(&parsed(src), true).unwrap();
    assert!(stats.folded >= 1, "{stats:?}");
    assert!(stats.dce >= 1, "{stats:?}");
}

#[test]
fn reuses_a_repeated_add() {
    let src = "fun f x = let val a = x + 1 val b = x + 1 in a + b end\nval r = f 2\n";
    assert_eq!(value_of(src, "r"), ("6".into(), "int".into()));
    let (_prog, stats, _) = gpu_compiler::opt::optimize(&parsed(src), true).unwrap();
    assert!(stats.cse >= 1, "{stats:?}");
}

#[test]
fn keeps_print_and_drops_the_unused_tuple() {
    let src = "fun f x = let val u = print \"Z\" val p = (x, x) in x end\nval r = f 1\n";
    let (output, rows) = ran(true, src).unwrap();
    assert_eq!(output, "Z");
    let row = rows.iter().find(|(n, _, _)| n == "r").unwrap();
    assert_eq!(row.1, "1");
    let (_prog, stats, _) = gpu_compiler::opt::optimize(&parsed(src), true).unwrap();
    assert!(stats.dce >= 1, "{stats:?}");
}

#[test]
fn conditional_print_stays_conditional() {
    let src = "fun f x = if x = 0 then print \"A\" else print \"B\"\nval a = f 0\n";
    let (output, _) = ran(true, src).unwrap();
    assert_eq!(output, "A");
    let src = "fun f x = if x = 0 then print \"A\" else print \"B\"\nval b = f 1\n";
    let (output, _) = ran(true, src).unwrap();
    assert_eq!(output, "B");
}

#[test]
fn gpu_token_packing_matches_the_cpu_lexer() {
    let mut src = "a".repeat(120);
    src.push_str(" fun map f nil = 1.2e~3 | x => x + ~1 (* c *) \"hi\\n\" #\"\\t\" _ :: => -> #");
    let cpu = lex_cpu(&src).unwrap();
    let gpu = gpu_compiler::gpu::lex_tokens(&src).unwrap();
    assert_eq!(gpu, cpu);
}

#[test]
fn occurs_check_rejects_on_the_gpu() {
    let message = compile("<test>", "val bad = fn f => f f", false, false)
        .err()
        .unwrap_or_else(|| panic!("expected an occurs error"))
        .message;
    assert!(message.contains("occurs"), "{message}");
}

#[test]
fn decision_tree_uses_the_needed_column() {
    // Maranget's boolean triple. Column y is needed for the first two rows,
    // so qba tests y before x or z. Every input still follows ML first-match.
    let src = "\
fun f x y z =
  case (x, y, z) of
    (_, false, true) => 1
  | (false, true, _) => 2
  | (_, _, false) => 3
  | (_, _, true) => 4
fun merge xs ys =
  case (xs, ys) of
    (nil, _) => 1
  | (_, nil) => 2
  | (_ :: _, _ :: _) => 3
datatype t = A of int * int | B of int
fun nest x =
  case x of
    A (1, n) => n
  | A (_, n) => n + 1
  | B n => n
val a = f false true false
val b = f true false true
val c = f true true false
val d = f true true true
val e = f false false true
val g = f false false false
val h = f false true true
val i = f true false false
val j = merge nil [1]
val k = merge [1] nil
val m = merge [1] [1]
val n = nest (A (1, 5))
val o = nest (A (2, 5))
val p = nest (B 7)
";
    let cpu = ran(true, src).unwrap();
    let gpu = ran(false, src).unwrap();
    assert_eq!(cpu, gpu);
    let by: std::collections::HashMap<_, _> = gpu
        .1
        .iter()
        .map(|(name, value, _)| (name.as_str(), value.as_str()))
        .collect();
    for (name, value) in [
        ("a", "2"),
        ("b", "1"),
        ("c", "3"),
        ("d", "4"),
        ("e", "1"),
        ("g", "3"),
        ("h", "2"),
        ("i", "3"),
        ("j", "1"),
        ("k", "2"),
        ("m", "3"),
        ("n", "5"),
        ("o", "6"),
        ("p", "7"),
    ] {
        assert_eq!(by[name], value, "{name}");
    }
    let (prog, _, _) = gpu_compiler::opt::optimize(&parsed(src), true).unwrap();
    let text = format!("{prog:?}");
    let body = text.split("name: \"f\"").nth(1).unwrap_or(&text);
    let body = body.split("name: \"merge\"").next().unwrap_or(body);
    // Components are projected in index order, so `.p0` precedes `.p1` in
    // the text. The switch is the first `false` test, and its scrutinee is
    // the temporary whose right-hand side binds `.p1` (column y).
    let false_at = body
        .find("Con(\"false\"")
        .expect("the first switch tests false");
    let scrut_at = body[..false_at]
        .rfind("Var(\".t")
        .expect("scrutinee of the false test");
    let name_start = scrut_at + "Var(\"".len();
    let name_end = name_start + body[name_start..].find('"').expect("scrutinee name");
    let scrut = &body[name_start..name_end];
    let binder = format!("node: Var(\"{scrut}\") }}, expr:");
    let bind_at = body[..false_at]
        .find(&binder)
        .unwrap_or_else(|| panic!("no binding for {scrut}"));
    let after = &body[bind_at + binder.len()..];
    let rhs = match after.find("Decl {") {
        Some(next) => &after[..next],
        None => after,
    };
    assert!(
        rhs.contains("Var(\".p1\")") && !rhs.contains("Var(\".p0\")"),
        "the first constructor test reads column y via {scrut}\n{rhs}"
    );
}

#[test]
fn column_switch_is_one_case() {
    let src = "\
datatype color = R | G | B
fun f x = case x of R => 1 | G => 2 | B => 3
val a = f R
val b = f G
val c = f B
";
    let cpu = ran(true, src).unwrap();
    let gpu = ran(false, src).unwrap();
    assert_eq!(cpu, gpu);
    let by: std::collections::HashMap<_, _> = gpu
        .1
        .iter()
        .map(|(name, value, _)| (name.as_str(), value.as_str()))
        .collect();
    assert_eq!(by["a"], "1");
    assert_eq!(by["b"], "2");
    assert_eq!(by["c"], "3");
    let (prog, _, _) = gpu_compiler::opt::optimize(&parsed(src), true).unwrap();
    let text = format!("{prog:?}");
    let body = text.split("name: \"f\"").nth(1).unwrap_or(&text);
    assert_eq!(
        body.matches("Case(").count(),
        1,
        "the declared constructors are the whole signature\n{body}"
    );
}

#[test]
fn partial_datatype_match_keeps_a_default() {
    let src = "\
datatype color = R | G | B
fun f x = case x of R => 1 | G => 2
val r = f B
";
    let cpu = compile("<test>", src, true, true).unwrap_err().message;
    let gpu = compile("<test>", src, false, true).unwrap_err().message;
    assert!(cpu.contains("match failed"), "{cpu}");
    assert!(gpu.contains("match failed"), "{gpu}");
    let (prog, _, _) = gpu_compiler::opt::optimize(&parsed(src), true).unwrap();
    let text = format!("{prog:?}");
    let body = text.split("name: \"f\"").nth(1).unwrap_or(&text);
    assert_eq!(
        body.matches("Case(").count(),
        2,
        "the missing constructor stays a default arm\n{body}"
    );
}

#[test]
fn local_datatype_signature_is_complete() {
    let src = "\
val a =
  let
    datatype color = R | G | B
    fun f x = case x of R => 1 | G => 2 | B => 3
  in
    f B
  end
";
    let cpu = ran(true, src).unwrap();
    let gpu = ran(false, src).unwrap();
    assert_eq!(cpu, gpu);
    let by: std::collections::HashMap<_, _> = gpu
        .1
        .iter()
        .map(|(name, value, _)| (name.as_str(), value.as_str()))
        .collect();
    assert_eq!(by["a"], "3");
    let (prog, _, _) = gpu_compiler::opt::optimize(&parsed(src), true).unwrap();
    let text = format!("{prog:?}");
    let body = text.split("name: \"f\"").nth(1).unwrap_or(&text);
    assert_eq!(
        body.matches("Case(").count(),
        1,
        "a datatype declared in the let closes the match\n{body}"
    );
}

#[test]
fn case_patterns_agree_on_cpu_and_gpu() {
    let src = "\
datatype 'a option = NONE | SOME of 'a
fun fst p = let val (a, b) = p in a end
fun len xs = case xs of nil => 0 | h :: t => 1 + len t
fun get o = case o of NONE => 0 | SOME n => n
fun nested x = case x of (1, y) => y | (_, y) => y + 1
fun lit s = case s of \"ab\" => 1 | _ => 2
fun ch c = case c of #\"z\" => 1 | _ => 0
val a = fst (3, 4)
val b = len [1, 2, 3]
val c = get (SOME 8)
val d = get NONE
val e = nested (1, 5)
val f = nested (2, 5)
val g = lit \"ab\"
val h = lit \"no\"
val i = ch #\"z\"
";
    let cpu = ran(true, src).unwrap();
    let gpu = ran(false, src).unwrap();
    assert_eq!(cpu, gpu);
    let by_name: std::collections::HashMap<_, _> = gpu
        .1
        .iter()
        .map(|(n, v, _)| (n.as_str(), v.as_str()))
        .collect();
    assert_eq!(by_name["a"], "3");
    assert_eq!(by_name["b"], "3");
    assert_eq!(by_name["c"], "8");
    assert_eq!(by_name["d"], "0");
    assert_eq!(by_name["e"], "5");
    assert_eq!(by_name["f"], "6");
    assert_eq!(by_name["g"], "1");
    assert_eq!(by_name["h"], "2");
    assert_eq!(by_name["i"], "1");
}

#[test]
fn untaken_case_arm_does_not_print() {
    let src = "fun f x = case x of 0 => print \"A\" | _ => print \"B\"\nval r = f 1\n";
    let (cpu_out, cpu_rows) = ran(true, src).unwrap();
    let (gpu_out, gpu_rows) = ran(false, src).unwrap();
    assert_eq!(cpu_out, "B");
    assert_eq!(gpu_out, "B");
    assert_eq!(cpu_rows, gpu_rows);
}

#[test]
fn non_exhaustive_case_fails_on_cpu_and_gpu() {
    let src = "fun f x = case x of 1 => 2\nval r = f 0\n";
    let cpu = compile("<test>", src, true, true).unwrap_err().message;
    let gpu = compile("<test>", src, false, true).unwrap_err().message;
    assert!(cpu.contains("match failed"), "{cpu}");
    assert!(gpu.contains("match failed"), "{gpu}");
}

#[test]
fn constant_arms_fold_to_one_literal() {
    let src = "\
fun f x = let val r = if x = 0 then 2 + 3 else 1 + 4 in r + 8 end
val a = f 0
val b = f 1
";
    let cpu = ran(true, src).unwrap();
    let gpu = ran(false, src).unwrap();
    assert_eq!(cpu, gpu);
    let by: std::collections::HashMap<_, _> = gpu
        .1
        .iter()
        .map(|(name, value, _)| (name.as_str(), value.as_str()))
        .collect();
    assert_eq!(by["a"], "13");
    assert_eq!(by["b"], "13");
    let (prog, _, _) = gpu_compiler::opt::optimize(&parsed(src), true).unwrap();
    let text = format!("{prog:?}");
    assert!(text.contains("LitInt(13)"), "{text}");
}

#[test]
fn constant_case_drops_the_dead_print() {
    let src = "fun f x = case 2 + 1 of 3 => x + 4 | _ => (print \"Z\"; 0)\nval r = f 5\n";
    let (cpu_out, cpu_rows) = ran(true, src).unwrap();
    let (gpu_out, gpu_rows) = ran(false, src).unwrap();
    assert_eq!(cpu_out, "");
    assert_eq!(gpu_out, "");
    assert_eq!(cpu_rows, gpu_rows);
    assert_eq!(gpu_rows.iter().find(|row| row.0 == "r").unwrap().1, "9");
    let (prog, _, _) = gpu_compiler::opt::optimize(&parsed(src), false).unwrap();
    assert!(!format!("{prog:?}").contains("\"Z\""), "{prog:?}");
}

#[test]
fn shared_adds_across_arms_and_dominators() {
    let src = "fun f x = if x = 0 then x + 1 else x + 1\nval a = f 0\nval b = f 1\n";
    let cpu = ran(true, src).unwrap();
    let gpu = ran(false, src).unwrap();
    assert_eq!(cpu, gpu);
    let by: std::collections::HashMap<_, _> = gpu
        .1
        .iter()
        .map(|(name, value, _)| (name.as_str(), value.as_str()))
        .collect();
    assert_eq!(by["a"], "1");
    assert_eq!(by["b"], "2");
    let (prog, _, _) = gpu_compiler::opt::optimize(&parsed(src), true).unwrap();
    let text = format!("{prog:?}");
    assert_eq!(text.matches("\"+\"").count(), 1, "{text}");

    let src = "\
fun f x = let val a = x + 1 val r = if x = 0 then x + 1 else 0 in r end
val a = f 0
val b = f 1
";
    let cpu = ran(true, src).unwrap();
    let gpu = ran(false, src).unwrap();
    assert_eq!(cpu, gpu);
    let by: std::collections::HashMap<_, _> = gpu
        .1
        .iter()
        .map(|(name, value, _)| (name.as_str(), value.as_str()))
        .collect();
    assert_eq!(by["a"], "1");
    assert_eq!(by["b"], "0");
    let (prog, _, _) = gpu_compiler::opt::optimize(&parsed(src), true).unwrap();
    let text = format!("{prog:?}");
    assert_eq!(text.matches("\"+\"").count(), 1, "{text}");
}

#[test]
fn gpu_optimization_matches_the_cpu() {
    let src = "\
fun f x = if x = 0 then x + 0 else x + 1
fun add n = fn y => n + y
val p = (1, 1)
";
    let (cpu_prog, cpu_stats, cpu_free) = gpu_compiler::opt::optimize(&parsed(src), true).unwrap();
    let (gpu_prog, gpu_stats, gpu_free) = gpu_compiler::opt::optimize(&parsed(src), false).unwrap();
    assert_eq!(format!("{cpu_prog:?}"), format!("{gpu_prog:?}"));
    assert_eq!(cpu_free, gpu_free);
    assert_eq!(cpu_stats.folded, gpu_stats.folded);
    assert_eq!(cpu_stats.cse, gpu_stats.cse);
    assert_eq!(cpu_stats.dce, gpu_stats.dce);
    assert!(gpu_stats.live_rounds >= 1, "{gpu_stats:?}");
}
