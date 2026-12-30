// RUN: lleq dump-store --struct Branch %s | FileCheck %s --check-prefix=BRANCH
// RUN: lleq dump-store --struct Independent %s | FileCheck %s --check-prefix=INDEPENDENT

module attributes {llzk.lang} {
  // A later join must distinguish the two updates on the else arm.
  struct.def @Branch {
    struct.member @out : !felt.type
    function.def @product(%x: !felt.type, %flag: i1) -> !struct.type<@Branch<[]>> {
      %self = struct.new : <@Branch<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %r:2 = scf.for %i = %lo to %hi step %step
          iter_args(%w = %x, %c = %x) -> (!felt.type, !felt.type) {
        %a = felt.add %w, %x
        %b = felt.add %c, %x
        scf.yield %a, %b : !felt.type, !felt.type
      }
      %sel:2 = scf.if %flag -> (!felt.type, !felt.type) {
        scf.yield %r#0, %r#1 : !felt.type, !felt.type
      } else {
        %plus = felt.add %r#0, %x
        %minus = felt.sub %r#1, %x
        scf.yield %plus, %minus : !felt.type, !felt.type
      }
      %u = felt.mul %sel#0, %x
      %v = felt.mul %sel#1, %x
      struct.writem %self[@out] = %u : !struct.type<@Branch<[]>>, !felt.type {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Branch<[]>>, !felt.type {product_source = "constrain"}
      constrain.eq %out, %v : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Branch<[]>>
    }
  }
  // BRANCH-DAG: out_w: felt.mul
  // BRANCH-DAG: out_c: felt.mul
  // BRANCH: out: not equivalent

  // Equal initial values do not relate exits of different loops.
  struct.def @Independent {
    struct.member @out : !felt.type
    function.def @product(%x: !felt.type) -> !struct.type<@Independent<[]>> {
      %self = struct.new : <@Independent<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %r:2 = scf.for %i = %lo to %hi step %step
          iter_args(%w = %x, %c = %x) -> (!felt.type, !felt.type) {
        %a = felt.add %w, %x
        %b = felt.add %c, %x
        scf.yield %a, %b : !felt.type, !felt.type
      }
      %three = arith.constant 3 : index
      %r2:2 = scf.for %i = %lo to %three step %step
          iter_args(%w = %x, %c = %x) -> (!felt.type, !felt.type) {
        %a = felt.add %w, %x
        %b = felt.add %c, %x
        scf.yield %a, %b : !felt.type, !felt.type
      }
      %u = felt.mul %r#0, %r#1
      %v = felt.mul %r2#0, %r2#1
      struct.writem %self[@out] = %u : !struct.type<@Independent<[]>>, !felt.type {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Independent<[]>>, !felt.type {product_source = "constrain"}
      constrain.eq %out, %v : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Independent<[]>>
    }
  }
  // INDEPENDENT-DAG: out_w: felt.mul
  // INDEPENDENT-DAG: out_c: felt.mul
  // INDEPENDENT: out: not equivalent
}
