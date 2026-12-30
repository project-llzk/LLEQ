// RUN: lleq dump-store --struct Dynamic %s | FileCheck %s --check-prefix=DYNAMIC
// RUN: lleq dump-store --struct Empty %s | FileCheck %s --check-prefix=EMPTY
// RUN: lleq dump-store --struct Forward %s | FileCheck %s --check-prefix=FORWARD
// RUN: lleq dump-store --struct Common %s | FileCheck %s --check-prefix=COMMON

module attributes {llzk.lang} {
  // The initial equality covers the zero-trip path for a symbolic bound.
  struct.def @Dynamic {
    struct.member @out : !felt.type
    function.def @product(%x: !felt.type, %n: index) -> !struct.type<@Dynamic<[]>> {
      %self = struct.new : <@Dynamic<[]>>
      %lo = arith.constant 0 : index
      %step = arith.constant 1 : index
      %r:2 = scf.for %i = %lo to %n step %step
          iter_args(%w = %x, %c = %x) -> (!felt.type, !felt.type) {
        %a = felt.add %w, %x
        %b = felt.add %c, %x
        scf.yield %a, %b : !felt.type, !felt.type
      }
      %u = felt.mul %r#0, %x
      %v = felt.mul %r#1, %x
      struct.writem %self[@out] = %u : !struct.type<@Dynamic<[]>>, !felt.type {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Dynamic<[]>>, !felt.type {product_source = "constrain"}
      constrain.eq %out, %v : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Dynamic<[]>>
    }
  }
  // DYNAMIC-DAG: out_w: felt.mul
  // DYNAMIC-DAG: out_c: felt.mul
  // DYNAMIC: out: equivalent

  // An empty loop retains its initial values.
  struct.def @Empty {
    struct.member @out : !felt.type
    function.def @product(%x: !felt.type) -> !struct.type<@Empty<[]>> {
      %self = struct.new : <@Empty<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 0 : index
      %step = arith.constant 1 : index
      %r:2 = scf.for %i = %lo to %hi step %step
          iter_args(%w = %x, %c = %x) -> (!felt.type, !felt.type) {
        %a = felt.add %w, %x
        %b = felt.add %c, %x
        scf.yield %a, %b : !felt.type, !felt.type
      }
      %u = felt.mul %r#0, %r#1
      %v = felt.mul %x, %x
      struct.writem %self[@out] = %u : !struct.type<@Empty<[]>>, !felt.type {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Empty<[]>>, !felt.type {product_source = "constrain"}
      constrain.eq %out, %v : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Empty<[]>>
    }
  }
  // EMPTY-DAG: out_w: felt.mul
  // EMPTY-DAG: out_c: felt.mul
  // EMPTY: out: equivalent

  // Pass-through results still equal the original argument.
  struct.def @Forward {
    struct.member @out : !felt.type
    function.def @product(%x: !felt.type) -> !struct.type<@Forward<[]>> {
      %self = struct.new : <@Forward<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %r:2 = scf.for %i = %lo to %hi step %step
          iter_args(%w = %x, %c = %x) -> (!felt.type, !felt.type) {
        scf.yield %w, %c : !felt.type, !felt.type
      }
      %u = felt.mul %r#0, %r#1
      %v = felt.mul %x, %x
      struct.writem %self[@out] = %u : !struct.type<@Forward<[]>>, !felt.type {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Forward<[]>>, !felt.type {product_source = "constrain"}
      constrain.eq %out, %v : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Forward<[]>>
    }
  }
  // FORWARD-DAG: out_w: felt.mul
  // FORWARD-DAG: out_c: felt.mul
  // FORWARD: out: equivalent

  // A common yield retains its relationship to an external expression.
  struct.def @Common {
    struct.member @out : !felt.type
    function.def @product(%x: !felt.type) -> !struct.type<@Common<[]>> {
      %self = struct.new : <@Common<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %term = felt.add %x, %x
      %r:2 = scf.for %i = %lo to %hi step %step
          iter_args(%w = %x, %c = %x) -> (!felt.type, !felt.type) {
        scf.yield %term, %term : !felt.type, !felt.type
      }
      %u = felt.mul %r#0, %r#1
      %v = felt.mul %term, %term
      struct.writem %self[@out] = %u : !struct.type<@Common<[]>>, !felt.type {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Common<[]>>, !felt.type {product_source = "constrain"}
      constrain.eq %out, %v : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Common<[]>>
    }
  }
  // COMMON-DAG: out_w: felt.mul
  // COMMON-DAG: out_c: felt.mul
  // COMMON: out: equivalent
}
