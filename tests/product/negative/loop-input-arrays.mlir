// RUN: lleq dump-store --struct WrongPower %s | FileCheck %s --check-prefix=WRONGPOWER
// RUN: lleq dump-store --struct WrongIndex %s | FileCheck %s --check-prefix=WRONGINDEX
// RUN: lleq dump-store --struct Mutable %s | FileCheck %s --check-prefix=MUTABLE
// RUN: lleq dump-store --struct Captured %s | FileCheck %s --check-prefix=CAPTURED

module attributes {llzk.lang} {
  // Only the witness power doubles. The sums can differ after the first bit.
  struct.def @WrongPower {
    struct.member @out : !felt.type
    function.def @product(%input: !array.type<10 x !felt.type>) -> !struct.type<@WrongPower<[]>> {
      %self = struct.new : <@WrongPower<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 10 : index
      %step = arith.constant 1 : index
      %zero = felt.const 0
      %one = felt.const 1
      %out = struct.readm %self[@out] : !struct.type<@WrongPower<[]>>, !felt.type {product_source = "constrain"}
      %r:4 = scf.for %i = %lo to %hi step %step
          iter_args(%pw = %one, %sw = %zero, %sc = %zero, %pc = %one)
          -> (!felt.type, !felt.type, !felt.type, !felt.type) {
        %bit = array.read %input[%i] : !array.type<10 x !felt.type>, !felt.type
        %tw = felt.mul %bit, %pw
        %tc = felt.mul %bit, %pc
        %w = felt.add %sw, %tw
        %c = felt.add %sc, %tc
        %nextW = felt.add %pw, %pw
        %nextC = felt.sub %pc, %pc
        scf.yield %nextW, %w, %c, %nextC : !felt.type, !felt.type, !felt.type, !felt.type
      }
      struct.writem %self[@out] = %r#1 : !struct.type<@WrongPower<[]>>, !felt.type {product_source = "compute"}
      constrain.eq %out, %r#2 : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@WrongPower<[]>>
    }
  }
  // WRONGPOWER-DAG: out_w:
  // WRONGPOWER-DAG: out_c:
  // WRONGPOWER: out: not equivalent

  // The constraint always reads slot zero, even when the witness writes slot one.
  struct.def @WrongIndex {
    struct.member @out : !array.type<2 x !felt.type>
    function.def @product(%input: !array.type<2 x !felt.type>) -> !struct.type<@WrongIndex<[]>> attributes {function.allow_non_native_field_ops} {
      %self = struct.new : <@WrongIndex<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %zero = felt.const 0
      %buf = array.new : <2 x !felt.type> {product_source = "compute"}
      %out = struct.readm %self[@out] : !struct.type<@WrongIndex<[]>>, !array.type<2 x !felt.type> {product_source = "constrain"}
      scf.for %i = %lo to %hi step %step {
        %wi = cast.tofelt %i : index, !felt.type
        %r:2 = scf.for %j = %lo to %hi step %step
            iter_args(%sw = %zero, %sc = %zero) -> (!felt.type, !felt.type) {
          %x = array.read %input[%j] : !array.type<2 x !felt.type>, !felt.type
          %term = felt.mul %x, %wi
          %w = felt.add %sw, %term
          %c = felt.add %sc, %term
          scf.yield %w, %c : !felt.type, !felt.type
        }
        %write = cast.toindex %wi : !felt.type
        array.write %buf[%write] = %r#0 : !array.type<2 x !felt.type>, !felt.type {product_source = "compute"}
        %v = array.read %out[%lo] : !array.type<2 x !felt.type>, !felt.type {product_source = "constrain"}
        constrain.eq %v, %r#1 : !felt.type {product_source = "constrain"}
      }
      struct.writem %self[@out] = %buf : !struct.type<@WrongIndex<[]>>, !array.type<2 x !felt.type> {product_source = "compute"}
      function.return %self : !struct.type<@WrongIndex<[]>>
    }
  }
  // WRONGINDEX-DAG: out_w[
  // WRONGINDEX-DAG: out_c[0]
  // WRONGINDEX: out: not equivalent

  // The loop body has no reads. Its initial values straddle a write to slot zero.
  struct.def @Mutable {
    struct.member @out : !felt.type
    function.def @product(%input: !array.type<2 x !felt.type>) -> !struct.type<@Mutable<[]>> {
      %self = struct.new : <@Mutable<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %zero = felt.const 0
      %out = struct.readm %self[@out] : !struct.type<@Mutable<[]>>, !felt.type {product_source = "constrain"}
      %before = array.read %input[%lo] : !array.type<2 x !felt.type>, !felt.type
      array.write %input[%lo] = %zero : !array.type<2 x !felt.type>, !felt.type {product_source = "compute"}
      %after = array.read %input[%lo] : !array.type<2 x !felt.type>, !felt.type
      %r:2 = scf.for %j = %lo to %hi step %step
          iter_args(%sw = %before, %sc = %after) -> (!felt.type, !felt.type) {
        %w = felt.add %sw, %before
        %c = felt.add %sc, %before
        scf.yield %w, %c : !felt.type, !felt.type
      }
      struct.writem %self[@out] = %r#0 : !struct.type<@Mutable<[]>>, !felt.type {product_source = "compute"}
      constrain.eq %out, %r#1 : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Mutable<[]>>
    }
  }
  // MUTABLE-DAG: out_w:
  // MUTABLE-DAG: out_c:
  // MUTABLE: out: not equivalent

  // The changed input also matters inside expressions captured by the loop.
  struct.def @Captured {
    struct.member @out : !felt.type
    function.def @product(%input: !array.type<2 x !felt.type>) -> !struct.type<@Captured<[]>> {
      %self = struct.new : <@Captured<[]>>
      %lo = arith.constant 0 : index
      %hi = arith.constant 2 : index
      %step = arith.constant 1 : index
      %zero = felt.const 0
      %out = struct.readm %self[@out] : !struct.type<@Captured<[]>>, !felt.type {product_source = "constrain"}
      %before = array.read %input[%lo] : !array.type<2 x !felt.type>, !felt.type
      array.write %input[%lo] = %zero : !array.type<2 x !felt.type>, !felt.type {product_source = "compute"}
      %after = array.read %input[%lo] : !array.type<2 x !felt.type>, !felt.type
      %left = felt.mul %before, %before
      %right = felt.mul %after, %after
      %r:2 = scf.for %j = %lo to %hi step %step
          iter_args(%sw = %zero, %sc = %zero) -> (!felt.type, !felt.type) {
        %w = felt.add %sw, %left
        %c = felt.add %sc, %right
        scf.yield %w, %c : !felt.type, !felt.type
      }
      struct.writem %self[@out] = %r#0 : !struct.type<@Captured<[]>>, !felt.type {product_source = "compute"}
      constrain.eq %out, %r#1 : !felt.type {product_source = "constrain"}
      function.return %self : !struct.type<@Captured<[]>>
    }
  }
  // CAPTURED-DAG: out_w:
  // CAPTURED-DAG: out_c:
  // CAPTURED: out: not equivalent
}
