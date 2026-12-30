// RUN: lleq dump-store --struct Sum %s | FileCheck %s

module attributes {llzk.lang} {
  struct.def @Sum {
    struct.member @out : !felt.type
    function.def @product(%x: !felt.type, %y: !felt.type) -> !struct.type<@Sum<[]>> {
      %self = struct.new : <@Sum<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      // The sums agree for one iteration. Once the powers split, the
      // next round must reconsider the sums with distinct powers.
      %r:4 = scf.for %i = %lo to %hi step %step
          iter_args(%w = %x, %c = %x, %p = %y, %q = %y)
          -> (!felt.type, !felt.type, !felt.type, !felt.type) {
        %a = felt.add %w, %p
        %b = felt.add %c, %q
        %double = felt.add %p, %p
        %zero = felt.sub %q, %q
        scf.yield %a, %b, %double, %zero : !felt.type, !felt.type, !felt.type, !felt.type
      }
      %u = felt.mul %r#0, %x
      %v = felt.mul %r#1, %x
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
