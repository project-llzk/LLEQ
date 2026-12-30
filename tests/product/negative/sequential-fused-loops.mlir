// RUN: lleq dump-store --struct Sum %s | FileCheck %s

module attributes {llzk.lang} {
  struct.def @Sum {
    struct.member @out : !felt.type
    function.def @product(%x: !felt.type) -> !struct.type<@Sum<[]>> {
      %self = struct.new : <@Sum<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      // The first loop diverges. Its two results initialize the next loop.
      %r:2 = scf.for %i = %lo to %hi step %step
          iter_args(%w = %x, %c = %x) -> (!felt.type, !felt.type) {
        %a = felt.add %w, %x
        %b = felt.sub %c, %x
        scf.yield %a, %b : !felt.type, !felt.type
      } {product_source = "fused"}

      %r2:2 = scf.for %i = %lo to %hi step %step
          iter_args(%w = %r#0, %c = %r#1) -> (!felt.type, !felt.type) {
        %a = felt.add %w, %x
        %b = felt.add %c, %x
        scf.yield %a, %b : !felt.type, !felt.type
      } {product_source = "fused"}
      %u = felt.mul %r2#0, %x
      %v = felt.mul %r2#1, %x
      struct.writem %self[@out] = %u : !struct.type<@Sum<[]>>, !felt.type {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Sum<[]>>, !felt.type {product_source = "constrain"}
      constrain.eq %out, %v : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Sum<[]>>
    }
  }
}

// Both downstream uses must reach the store.
// CHECK-DAG: out_w: felt.mul
// CHECK-DAG: out_c: felt.mul
// CHECK: out: not equivalent
