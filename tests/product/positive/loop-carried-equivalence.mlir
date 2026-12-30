// RUN: lleq dump-store --struct Sum %s | FileCheck %s

module attributes {llzk.lang} {
  struct.def @Sum {
    struct.member @out : !felt.type
    function.def @product(%x: !felt.type) -> !struct.type<@Sum<[]>> {
      %self = struct.new : <@Sum<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      // Only two of the three initially equal arguments stay equal.
      %r:3 = scf.for %i = %lo to %hi step %step
          iter_args(%w = %x, %c = %x, %other = %x)
          -> (!felt.type, !felt.type, !felt.type) {
        %a = felt.add %w, %x
        %b = felt.add %c, %x
        %d = felt.sub %other, %x
        scf.yield %a, %b, %d : !felt.type, !felt.type, !felt.type
      } {product_source = "fused"}
      %u = felt.mul %r#0, %r#2
      %v = felt.mul %r#1, %r#2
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
// CHECK: out: equivalent
