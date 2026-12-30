// RUN: lleq dump-store --struct MixLast %s | FileCheck %s --check-prefix=MIXLAST
// RUN: lleq dump-store --struct Mix %s | FileCheck %s --check-prefix=MIX
// RUN: lleq dump-store --struct Bits %s | FileCheck %s --check-prefix=BITS

module attributes {llzk.lang} {
  // main65 accumulates equal products from separate input reads.
  struct.def @MixLast {
    struct.member @out : !felt.type
    function.def @product(%input: !array.type<2 x !felt.type>) -> !struct.type<@MixLast<[]>> {
      %self = struct.new : <@MixLast<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %zero = felt.const 0
      %weight = felt.const 10
      %out = struct.readm %self[@out] : !struct.type<@MixLast<[]>>, !felt.type {product_source = "constrain"}
      %r:2 = scf.for %j = %lo to %hi step %step
          iter_args(%sw = %zero, %sc = %zero) -> (!felt.type, !felt.type) {
        %x = array.read %input[%j] : !array.type<2 x !felt.type>, !felt.type
        %term = felt.mul %x, %weight
        %w = felt.add %sw, %term
        %y = array.read %input[%j] : !array.type<2 x !felt.type>, !felt.type
        %other = felt.mul %y, %weight
        %c = felt.add %sc, %other
        scf.yield %w, %c : !felt.type, !felt.type
      }
      struct.writem %self[@out] = %r#0 : !struct.type<@MixLast<[]>>, !felt.type {product_source = "compute"}
      constrain.eq %out, %r#1 : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@MixLast<[]>>
    }
  }
  // MIXLAST-DAG: out_w:
  // MIXLAST-DAG: out_c:
  // MIXLAST: out: equivalent

  // main17 and main64 cast the outer index on both sides of the inner loop.
  struct.def @Mix {
    struct.member @out : !array.type<2 x !felt.type>
    function.def @product(%input: !array.type<2 x !felt.type>) -> !struct.type<@Mix<[]>> attributes {function.allow_non_native_field_ops} {
      %self = struct.new : <@Mix<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %zero = felt.const 0
      %weight = felt.const 10
      %buf = array.new : <2 x !felt.type> {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@Mix<[]>>, !array.type<2 x !felt.type> {product_source = "constrain"}
      scf.for %i = %lo to %hi step %step {
        %wi = cast.tofelt %i : index, !felt.type
        %ci = cast.tofelt %i : index, !felt.type
        %r:2 = scf.for %j = %lo to %hi step %step
            iter_args(%sw = %zero, %sc = %zero) -> (!felt.type, !felt.type) {
          %x = array.read %input[%j] : !array.type<2 x !felt.type>, !felt.type
          %term = felt.mul %x, %weight
          %w = felt.add %sw, %term
          %c = felt.add %sc, %term
          scf.yield %w, %c : !felt.type, !felt.type
        }
        %write = cast.toindex %wi : !felt.type
        array.write %buf[%write] = %r#0 : !array.type<2 x !felt.type>, !felt.type {product_source = "compute"}
        %read = cast.toindex %ci : !felt.type
        %v = array.read %out[%read] : !array.type<2 x !felt.type>, !felt.type {product_source = "constrain"}
        constrain.eq %v, %r#1 : !felt.type {product_source = "constrain"}
      }
      struct.writem %self[@out] = %buf : !struct.type<@Mix<[]>>, !array.type<2 x !felt.type> {product_source = "compute"}
      function.return %self : !struct.type<@Mix<[]>>
    }
  }
  // MIX-DAG: out_w[
  // MIX-DAG: out_c[
  // MIX: out: equivalent

  // main76 needs both the powers (0, 3) and the sums (1, 2) to agree.
  struct.def @Bits {
    struct.member @out : !felt.type
    function.def @product(%input: !array.type<10 x !felt.type>) -> !struct.type<@Bits<[]>> {
      %self = struct.new : <@Bits<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 10 : index
      %step = arith.constant 1 : index
      %zero = felt.const 0
      %one = felt.const 1
      %out = struct.readm %self[@out] : !struct.type<@Bits<[]>>, !felt.type {product_source = "constrain"}
      %r:4 = scf.for %i = %lo to %hi step %step
          iter_args(%pw = %one, %sw = %zero, %sc = %zero, %pc = %one)
          -> (!felt.type, !felt.type, !felt.type, !felt.type) {
        %bit = array.read %input[%i] : !array.type<10 x !felt.type>, !felt.type
        %tw = felt.mul %bit, %pw
        %tc = felt.mul %bit, %pc
        %w = felt.add %sw, %tw
        %c = felt.add %sc, %tc
        %nextW = felt.add %pw, %pw
        %nextC = felt.add %pc, %pc
        scf.yield %nextW, %w, %c, %nextC : !felt.type, !felt.type, !felt.type, !felt.type
      }
      struct.writem %self[@out] = %r#1 : !struct.type<@Bits<[]>>, !felt.type {product_source = "compute"}
      constrain.eq %out, %r#2 : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Bits<[]>>
    }
  }
  // BITS-DAG: out_w:
  // BITS-DAG: out_c:
  // BITS: out: equivalent
}
