/* Copyright (c) 2019-2022 Hans-Kristian Arntzen for Valve Corporation
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "dxil_arithmetic.hpp"
#include "dxil_common.hpp"
#include "opcodes/converter_impl.hpp"
#include <string.h>

namespace dxil_spv
{
bool emit_imad_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	// FIXME: Do we need to deal with intermediate mul overflow here somehow?

	Operation *mul = impl.allocate(spv::OpIMul, impl.get_type_id(instruction->getType()));
	mul->add_id(impl.get_id_for_value(instruction->getOperand(1)));
	mul->add_id(impl.get_id_for_value(instruction->getOperand(2)));
	impl.add(mul);

	Operation *add = impl.allocate(spv::OpIAdd, instruction);
	add->add_id(mul->id);
	add->add_id(impl.get_id_for_value(instruction->getOperand(3)));
	impl.add(add);
	return true;
}

bool emit_fmad_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto &builder = impl.builder();
	spv::Id result_id;

	if (impl.options.vulpixe_math_nv && instruction->getMetadata("dx.precise") != nullptr &&
	    instruction->getType()->getTypeID() == llvm::Type::TypeID::FloatTyID)
	{
		// vulpixe: native NVIDIA D3D12 executes a precise f32 mad as one fused FFMA (measured: WGSL fma() and
		// mat*vec under DXC /Gis give fused-chain bits on a real RTX 3050). NoContraction keeps it deterministic.
		if (!impl.glsl_std450_ext)
			impl.glsl_std450_ext = builder.import("GLSL.std.450");
		Operation *op = impl.allocate(spv::OpExtInst, instruction);
		op->add_id(impl.glsl_std450_ext);
		op->add_literal(GLSLstd450Fma);
		for (unsigned i = 1; i < 4; i++)
			op->add_id(impl.get_id_for_value(instruction->getOperand(i)));
		impl.add(op);
		builder.addDecoration(op->id, spv::DecorationNoContraction);
		result_id = op->id;
	}
	else if (instruction->getMetadata("dx.precise") != nullptr)
	{
		// DXIL docs says to split the expression explicitly.
		// HLSL docs says it just has to be invariant.
		// These conflict since we could have used NoContract FMA instead,
		// but at least Big Navi splits fmac into mul + add when doing nocontract fma(), so ...
		spv::Id type_id = impl.get_type_id(instruction->getType());
		Operation *mul_op = impl.allocate(spv::OpFMul, type_id);
		mul_op->add_id(impl.get_id_for_value(instruction->getOperand(1)));
		mul_op->add_id(impl.get_id_for_value(instruction->getOperand(2)));
		impl.add(mul_op);
		builder.addDecoration(mul_op->id, spv::DecorationNoContraction);

		impl.decorate_relaxed_precision(instruction->getType(), mul_op->id, false);

		Operation *add_op = impl.allocate(spv::OpFAdd, instruction);
		add_op->add_id(mul_op->id);
		add_op->add_id(impl.get_id_for_value(instruction->getOperand(3)));
		impl.add(add_op);
		builder.addDecoration(add_op->id, spv::DecorationNoContraction);

		result_id = add_op->id;
	}
	else
	{
		if (!impl.glsl_std450_ext)
			impl.glsl_std450_ext = builder.import("GLSL.std.450");

		Operation *op = impl.allocate(spv::OpExtInst, instruction);
		op->add_id(impl.glsl_std450_ext);
		op->add_literal(GLSLstd450Fma);
		for (unsigned i = 1; i < 4; i++)
			op->add_id(impl.get_id_for_value(instruction->getOperand(i)));
		impl.add(op);

		result_id = op->id;
	}

	impl.decorate_relaxed_precision(instruction->getType(), result_id, false);
	return true;
}

bool emit_isfinite_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto &builder = impl.builder();
	// There is an OpIsFinite instruction, but it's only supported in kernel mode, so we have to decompose here.

	Operation *nan_op = impl.allocate(spv::OpIsNan, builder.makeBoolType());
	Operation *inf_op = impl.allocate(spv::OpIsInf, builder.makeBoolType());
	nan_op->add_id(impl.get_id_for_value(instruction->getOperand(1)));
	inf_op->add_id(impl.get_id_for_value(instruction->getOperand(1)));

	impl.add(nan_op);
	impl.add(inf_op);

	Operation *non_finite_op = impl.allocate(spv::OpLogicalOr, builder.makeBoolType());
	non_finite_op->add_ids({ nan_op->id, inf_op->id });
	impl.add(non_finite_op);

	Operation *op = impl.allocate(spv::OpLogicalNot, instruction);
	op->add_id(non_finite_op->id);
	impl.add(op);
	return true;
}

bool emit_find_high_bit_instruction(GLSLstd450 opcode, Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto &builder = impl.builder();
	if (!impl.glsl_std450_ext)
		impl.glsl_std450_ext = builder.import("GLSL.std.450");

	// This is actually CLZ, and not FindMSB.
	Operation *msb_op = impl.allocate(spv::OpExtInst, impl.get_type_id(instruction->getType()));
	{
		msb_op->add_id(impl.glsl_std450_ext);
		msb_op->add_literal(opcode);
		msb_op->add_id(impl.get_id_for_value(instruction->getOperand(1)));
		impl.add(msb_op);
	}

	Operation *eq_neg1_op = impl.allocate(spv::OpIEqual, builder.makeBoolType());
	{
		eq_neg1_op->add_ids({ msb_op->id, builder.makeUintConstant(~0u) });
		impl.add(eq_neg1_op);
	}

	Operation *msb_sub_op = impl.allocate(spv::OpISub, impl.get_type_id(instruction->getType()));
	{
		msb_sub_op->add_ids({ builder.makeUintConstant(31), msb_op->id });
		impl.add(msb_sub_op);
	}

	Operation *op = impl.allocate(spv::OpSelect, instruction);
	op->add_ids({ eq_neg1_op->id, builder.makeUintConstant(~0u), msb_sub_op->id });
	impl.add(op);
	return true;
}

bool emit_dxil_std450_binary_instruction(GLSLstd450 opcode, Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto &builder = impl.builder();
	if (!impl.glsl_std450_ext)
		impl.glsl_std450_ext = builder.import("GLSL.std.450");

	Operation *op = impl.allocate(spv::OpExtInst, instruction);
	op->add_id(impl.glsl_std450_ext);
	op->add_literal(opcode);
	for (unsigned i = 1; i < 3; i++)
		op->add_id(impl.get_id_for_value(instruction->getOperand(i)));

	impl.add(op);
	impl.decorate_relaxed_precision(instruction->getType(), op->id, false);
	return true;
}

bool emit_dxil_std450_trinary_instruction(GLSLstd450 opcode, Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto &builder = impl.builder();
	if (!impl.glsl_std450_ext)
		impl.glsl_std450_ext = builder.import("GLSL.std.450");

	Operation *op = impl.allocate(spv::OpExtInst, instruction);
	op->add_id(impl.glsl_std450_ext);
	op->add_literal(opcode);

	for (unsigned i = 1; i < 4; i++)
		op->add_id(impl.get_id_for_value(instruction->getOperand(i)));

	impl.add(op);
	impl.decorate_relaxed_precision(instruction->getType(), op->id, false);
	return true;
}

bool emit_dxil_std450_unary_instruction(GLSLstd450 opcode, Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto &builder = impl.builder();
	if (!impl.glsl_std450_ext)
		impl.glsl_std450_ext = builder.import("GLSL.std.450");

	Operation *op = impl.allocate(spv::OpExtInst, instruction);
	op->add_id(impl.glsl_std450_ext);
	op->add_literal(opcode);
	op->add_id(impl.get_id_for_value(instruction->getOperand(1)));

	impl.add(op);
	impl.decorate_relaxed_precision(instruction->getType(), op->id, false);
	return true;
}

static float float_from_bits(uint32_t bits)
{
	float f;
	memcpy(&f, &bits, sizeof(f));
	return f;
}

bool emit_dxil_atan_nv_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	// Inline sequence matching native NVIDIA D3D12 atanf bits on all 4096 reference inputs
	// and the 65536-input full-range set. Source: driver-lab/stress/castq/atan/RESULTS.md
	// and shaders/fuel_atan.comp (CUDA libdevice __nv_atanf core + FastTwoSum pi/2).
	// Only f32 gets this path; half/double keep GLSL.std.450 Atan. Only when the caller asks for it
	// (OptionVulpixeMathNV: the client presents an NVIDIA adapter); otherwise the server driver's atan.
	if (!impl.options.vulpixe_math_nv || instruction->getType()->getTypeID() != llvm::Type::TypeID::FloatTyID)
		return emit_dxil_std450_unary_instruction(GLSLstd450Atan, impl, instruction);

	auto &builder = impl.builder();
	if (!impl.glsl_std450_ext)
		impl.glsl_std450_ext = builder.import("GLSL.std.450");

	spv::Id float_type = impl.get_type_id(instruction->getType());
	spv::Id uint_type = builder.makeUintType(32);
	spv::Id a = impl.get_id_for_value(instruction->getOperand(1));

	// GLSL `precise` maps to NoContraction on every float arithmetic result.
	auto binop = [&](spv::Op op, spv::Id lhs, spv::Id rhs, bool no_contraction) -> spv::Id {
		Operation *res = impl.allocate(op, float_type);
		res->add_ids({ lhs, rhs });
		impl.add(res);
		if (no_contraction)
			builder.addDecoration(res->id, spv::DecorationNoContraction);
		return res->id;
	};
	auto fma = [&](spv::Id x, spv::Id y, spv::Id z) -> spv::Id {
		Operation *res = impl.allocate(spv::OpExtInst, float_type);
		res->add_id(impl.glsl_std450_ext);
		res->add_literal(GLSLstd450Fma);
		res->add_ids({ x, y, z });
		impl.add(res);
		return res->id;
	};
	auto fsel = [&](spv::Id cond, spv::Id if_true, spv::Id if_false) -> spv::Id {
		Operation *res = impl.allocate(spv::OpSelect, float_type);
		res->add_ids({ cond, if_true, if_false });
		impl.add(res);
		return res->id;
	};
	auto fcmp = [&](spv::Op op, spv::Id lhs, spv::Id rhs) -> spv::Id {
		Operation *res = impl.allocate(op, builder.makeBoolType());
		res->add_ids({ lhs, rhs });
		impl.add(res);
		return res->id;
	};

	Operation *abs_op = impl.allocate(spv::OpExtInst, float_type);
	abs_op->add_id(impl.glsl_std450_ext);
	abs_op->add_literal(GLSLstd450FAbs);
	abs_op->add_id(a);
	impl.add(abs_op);
	spv::Id t = abs_op->id;

	spv::Id one = builder.makeFloatConstant(1.0f);
	spv::Id gt = fcmp(spv::OpFOrdGreaterThan, t, one);
	spv::Id r = fsel(gt, binop(spv::OpFDiv, one, t, true), t);
	spv::Id s = binop(spv::OpFMul, r, r, true);

	// Exact float32 bit patterns: coefficients from fuel_atan.comp / CUDA libdevice __nv_atanf.
	spv::Id p0 = fma(builder.makeFloatConstant(float_from_bits(0x3b2090aau)), s,
	                 builder.makeFloatConstant(float_from_bits(0xbc6be14fu)));
	spv::Id p1 = fma(p0, s, builder.makeFloatConstant(float_from_bits(0x3d23397eu)));
	spv::Id p2 = fma(p1, s, builder.makeFloatConstant(float_from_bits(0xbd948a7au)));
	spv::Id p3 = fma(p2, s, builder.makeFloatConstant(float_from_bits(0x3dd76b21u)));
	spv::Id p4 = fma(p3, s, builder.makeFloatConstant(float_from_bits(0xbe111e88u)));
	spv::Id p5 = fma(p4, s, builder.makeFloatConstant(float_from_bits(0x3e4caf60u)));
	spv::Id p6 = fma(p5, s, builder.makeFloatConstant(float_from_bits(0xbeaaaa27u)));
	spv::Id ps = binop(spv::OpFMul, p6, s, true);
	spv::Id res0 = fma(ps, r, r);

	// FastTwoSum pi/2 compensation; both sides of the select are pure so bit-identical.
	spv::Id p2hi = builder.makeFloatConstant(float_from_bits(0x3fc90fdbu));
	spv::Id p2lo = builder.makeFloatConstant(float_from_bits(0xb33bbd2eu));
	spv::Id hi = binop(spv::OpFSub, p2hi, res0, true);
	spv::Id err = binop(spv::OpFSub, binop(spv::OpFSub, p2hi, hi, true), res0, true);
	spv::Id res_gt = binop(spv::OpFAdd, hi, binop(spv::OpFAdd, err, p2lo, true), true);
	spv::Id res = fsel(gt, res_gt, res0);

	// Sign copy guarded by t <= +inf so NaN passes through unchanged.
	spv::Id le_inf = fcmp(spv::OpFOrdLessThanEqual, t, builder.makeFloatConstant(float_from_bits(0x7f800000u)));
	Operation *res_bits_op = impl.allocate(spv::OpBitcast, uint_type);
	res_bits_op->add_id(res);
	impl.add(res_bits_op);
	Operation *abs_bits_op = impl.allocate(spv::OpBitwiseAnd, uint_type);
	abs_bits_op->add_ids({ res_bits_op->id, builder.makeUintConstant(0x7fffffffu) });
	impl.add(abs_bits_op);
	Operation *a_bits_op = impl.allocate(spv::OpBitcast, uint_type);
	a_bits_op->add_id(a);
	impl.add(a_bits_op);
	Operation *sign_bits_op = impl.allocate(spv::OpBitwiseAnd, uint_type);
	sign_bits_op->add_ids({ a_bits_op->id, builder.makeUintConstant(0x80000000u) });
	impl.add(sign_bits_op);
	Operation *signed_bits_op = impl.allocate(spv::OpBitwiseOr, uint_type);
	signed_bits_op->add_ids({ abs_bits_op->id, sign_bits_op->id });
	impl.add(signed_bits_op);
	Operation *signed_res_op = impl.allocate(spv::OpBitcast, float_type);
	signed_res_op->add_id(signed_bits_op->id);
	impl.add(signed_res_op);

	Operation *out_op = impl.allocate(spv::OpSelect, instruction);
	out_op->add_ids({ le_inf, signed_res_op->id, res });
	impl.add(out_op);
	return true;
}

namespace
{
struct NVFloatOps
{
	Converter::Impl &impl;
	spv::Builder &builder;
	spv::Id float_type;
	spv::Id uint_type;

	NVFloatOps(Converter::Impl &impl_, spv::Id float_type_)
		: impl(impl_), builder(impl_.builder()), float_type(float_type_), uint_type(builder.makeUintType(32))
	{
		if (!impl.glsl_std450_ext)
			impl.glsl_std450_ext = builder.import("GLSL.std.450");
	}

	spv::Id fconst(uint32_t bits) { return builder.makeFloatConstant(float_from_bits(bits)); }
	spv::Id uconst(uint32_t value) { return builder.makeUintConstant(value); }

	spv::Id binop(spv::Op op, spv::Id lhs, spv::Id rhs)
	{
		Operation *res = impl.allocate(op, float_type);
		res->add_ids({ lhs, rhs });
		impl.add(res);
		builder.addDecoration(res->id, spv::DecorationNoContraction);
		return res->id;
	}

	spv::Id fneg(spv::Id x)
	{
		Operation *res = impl.allocate(spv::OpFNegate, float_type);
		res->add_id(x);
		impl.add(res);
		builder.addDecoration(res->id, spv::DecorationNoContraction);
		return res->id;
	}

	spv::Id fma(spv::Id x, spv::Id y, spv::Id z)
	{
		Operation *res = impl.allocate(spv::OpExtInst, float_type);
		res->add_id(impl.glsl_std450_ext);
		res->add_literal(GLSLstd450Fma);
		res->add_ids({ x, y, z });
		impl.add(res);
		return res->id;
	}

	spv::Id unary_ext(GLSLstd450 opcode, spv::Id x)
	{
		Operation *res = impl.allocate(spv::OpExtInst, float_type);
		res->add_id(impl.glsl_std450_ext);
		res->add_literal(opcode);
		res->add_id(x);
		impl.add(res);
		return res->id;
	}

	spv::Id select(spv::Id cond, spv::Id if_true, spv::Id if_false)
	{
		Operation *res = impl.allocate(spv::OpSelect, float_type);
		res->add_ids({ cond, if_true, if_false });
		impl.add(res);
		return res->id;
	}

	void select_result(const llvm::CallInst *instruction, spv::Id cond, spv::Id if_true, spv::Id if_false)
	{
		Operation *res = impl.allocate(spv::OpSelect, instruction);
		res->add_ids({ cond, if_true, if_false });
		impl.add(res);
	}

	spv::Id cmp(spv::Op op, spv::Id lhs, spv::Id rhs)
	{
		Operation *res = impl.allocate(op, builder.makeBoolType());
		res->add_ids({ lhs, rhs });
		impl.add(res);
		return res->id;
	}

	spv::Id lognot(spv::Id cond)
	{
		Operation *res = impl.allocate(spv::OpLogicalNot, builder.makeBoolType());
		res->add_id(cond);
		impl.add(res);
		return res->id;
	}

	spv::Id to_uint(spv::Id x)
	{
		Operation *res = impl.allocate(spv::OpBitcast, uint_type);
		res->add_id(x);
		impl.add(res);
		return res->id;
	}

	spv::Id to_float(spv::Id x)
	{
		Operation *res = impl.allocate(spv::OpBitcast, float_type);
		res->add_id(x);
		impl.add(res);
		return res->id;
	}

	spv::Id and_const(spv::Id x, uint32_t mask)
	{
		Operation *res = impl.allocate(spv::OpBitwiseAnd, uint_type);
		res->add_ids({ x, uconst(mask) });
		impl.add(res);
		return res->id;
	}

	spv::Id or_const(spv::Id x, uint32_t value)
	{
		Operation *res = impl.allocate(spv::OpBitwiseOr, uint_type);
		res->add_ids({ x, uconst(value) });
		impl.add(res);
		return res->id;
	}

	spv::Id or_ids(spv::Id x, spv::Id y)
	{
		Operation *res = impl.allocate(spv::OpBitwiseOr, uint_type);
		res->add_ids({ x, y });
		impl.add(res);
		return res->id;
	}

	spv::Id shl_const(spv::Id x, uint32_t shift)
	{
		Operation *res = impl.allocate(spv::OpShiftLeftLogical, uint_type);
		res->add_ids({ x, uconst(shift) });
		impl.add(res);
		return res->id;
	}

	spv::Id abs_bits(spv::Id x) { return to_float(and_const(to_uint(x), 0x7fffffffu)); }
};
} // namespace

namespace
{
struct NVTanhOps
{
	Converter::Impl &impl;
	spv::Builder &builder;
	spv::Id float_type;
	spv::Id bool_type;
	spv::Id uint_type;
	spv::Id int_type;
	spv::Id uint64_type;
	spv::Id glsl_ext;

	NVTanhOps(Converter::Impl &impl_, spv::Id float_type_)
	    : impl(impl_)
	    , builder(impl_.builder())
	    , float_type(float_type_)
	    , bool_type(builder.makeBoolType())
	    , uint_type(builder.makeUintType(32))
	    , int_type(builder.makeIntType(32))
	    , uint64_type(builder.makeUintType(64))
	{
		if (!impl.glsl_std450_ext)
			impl.glsl_std450_ext = builder.import("GLSL.std.450");
		glsl_ext = impl.glsl_std450_ext;
	}

	spv::Id u32(uint32_t v) { return builder.makeUintConstant(v); }
	spv::Id i32(int32_t v) { return builder.makeIntConstant(v); }
	spv::Id u64(uint64_t v) { return builder.makeUint64Constant(v); }

	spv::Id binop(spv::Op op, spv::Id type, spv::Id lhs, spv::Id rhs)
	{
		Operation *res = impl.allocate(op, type);
		res->add_ids({ lhs, rhs });
		impl.add(res);
		return res->id;
	}

	spv::Id unary(spv::Op op, spv::Id type, spv::Id x)
	{
		Operation *res = impl.allocate(op, type);
		res->add_id(x);
		impl.add(res);
		return res->id;
	}

	spv::Id select(spv::Id type, spv::Id cond, spv::Id if_true, spv::Id if_false)
	{
		Operation *res = impl.allocate(spv::OpSelect, type);
		res->add_ids({ cond, if_true, if_false });
		impl.add(res);
		return res->id;
	}

	spv::Id cmp(spv::Op op, spv::Id lhs, spv::Id rhs)
	{
		return binop(op, bool_type, lhs, rhs);
	}

	spv::Id ext_inst(GLSLstd450 opcode, spv::Id type, spv::Id x)
	{
		Operation *res = impl.allocate(spv::OpExtInst, type);
		res->add_id(glsl_ext);
		res->add_literal(opcode);
		res->add_id(x);
		impl.add(res);
		return res->id;
	}

	spv::Id s15(spv::Id v)
	{
		spv::Id drop = u32(0);
		for (unsigned i = 0; i < 14; i++)
		{
			uint32_t mask = (1u << (14u - i)) - 1u;
			spv::Id term;
			if (i == 0)
			{
				spv::Id bit = binop(spv::OpBitwiseAnd, uint_type, v, u32(1));
				spv::Id masked = binop(spv::OpBitwiseAnd, uint_type, v, u32(mask));
				term = binop(spv::OpIMul, uint_type, bit, masked);
			}
			else
			{
				spv::Id shifted = binop(spv::OpShiftRightLogical, uint_type, v, u32(i));
				spv::Id bit = binop(spv::OpBitwiseAnd, uint_type, shifted, u32(1));
				spv::Id masked = binop(spv::OpBitwiseAnd, uint_type, v, u32(mask));
				spv::Id shl = binop(spv::OpShiftLeftLogical, uint_type, masked, u32(i));
				term = binop(spv::OpIMul, uint_type, bit, shl);
			}
			drop = binop(spv::OpIAdd, uint_type, drop, term);
		}
		spv::Id sq = binop(spv::OpIMul, uint_type, v, v);
		spv::Id diff = binop(spv::OpISub, uint_type, sq, drop);
		return binop(spv::OpShiftRightLogical, uint_type, diff, u32(15));
	}
};

spv::Id make_const_u32_table(Converter::Impl &impl, const char *name, const uint32_t *values, size_t count)
{
	auto &builder = impl.builder();
	spv::Id elem_type = builder.makeUintType(32);
	spv::Id array_type = builder.makeArrayType(elem_type, builder.makeUintConstant((uint32_t)count), 0);
	Vector<spv::Id> elems(count);
	for (size_t i = 0; i < count; i++)
		elems[i] = builder.makeUintConstant(values[i]);
	spv::Id init = builder.makeCompositeConstant(array_type, elems);
	return impl.create_variable_with_initializer(spv::StorageClassPrivate, array_type, init, name);
}

spv::Id make_const_u64_table(Converter::Impl &impl, const char *name, const uint64_t *values, size_t count)
{
	auto &builder = impl.builder();
	spv::Id elem_type = builder.makeUintType(64);
	spv::Id array_type = builder.makeArrayType(elem_type, builder.makeUintConstant((uint32_t)count), 0);
	Vector<spv::Id> elems(count);
	for (size_t i = 0; i < count; i++)
		elems[i] = builder.makeUint64Constant(values[i]);
	spv::Id init = builder.makeCompositeConstant(array_type, elems);
	return impl.create_variable_with_initializer(spv::StorageClassPrivate, array_type, init, name);
}

spv::Id load_const_table_elem(Converter::Impl &impl, spv::Id table_var, spv::Id elem_type, spv::Id index)
{
	auto &builder = impl.builder();
	Operation *chain = impl.allocate(spv::OpAccessChain,
	                                 builder.makePointer(spv::StorageClassPrivate, elem_type));
	chain->add_ids({ table_var, index });
	impl.add(chain);
	Operation *load = impl.allocate(spv::OpLoad, elem_type);
	load->add_id(chain->id);
	impl.add(load);
	return load->id;
}
} // namespace

bool emit_dxil_asin_nv_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	// Inline sequence matching CUDA libdevice __nv_asinf / native NVIDIA D3D12 Asin.
	// Source: driver-lab/stress/castq/i32/nv/fuel_asinf.comp (verified bit-exact on RTX 2080 Ti).
	// GLSL:
	//   t = absbits(a); f3 = fma(t, -0.5, 0.5); f4 = inversesqrt(f3);
	//   f5 = f4*f3; f6 = f4*(-0.5); f7 = fma(f5, f6, 0.5); f8 = fma(f5, f7, f5);
	//   f9 = (t==1) ? 0 : f8; p3 = t > 0.56; f10 = p3 ? f9 : t;
	//   f11 = f10*f10; f12..f15 = Horner fma; f16 = f11*f15; f17 = fma(f16, f10, f10);
	//   f18 = f17*(-2); fS = fma_hi + f18; fZ = fS - fma_hi; fE = f18 - fZ;
	//   fT = fE + fma_lo; f20 = fS + fT; f21 = p3 ? f20 : f17;
	//   p4 = (f21 == f21); f22 = bits(f21) | sign(a); f23 = p4 ? f22 : f21;
	//   result = (bits(t) < 0x00800000) ? a : f23;
	// Only f32 gets this path; half/double keep GLSL.std.450 Asin.
	if (!impl.options.vulpixe_math_nv || instruction->getType()->getTypeID() != llvm::Type::TypeID::FloatTyID)
		return emit_dxil_std450_unary_instruction(GLSLstd450Asin, impl, instruction);

	spv::Id float_type = impl.get_type_id(instruction->getType());
	spv::Id a = impl.get_id_for_value(instruction->getOperand(1));
	NVFloatOps op(impl, float_type);

	spv::Id t = op.abs_bits(a);
	spv::Id f3 = op.fma(t, op.fconst(0xbf000000u), op.fconst(0x3f000000u));
	spv::Id f4 = op.unary_ext(GLSLstd450InverseSqrt, f3);
	spv::Id f5 = op.binop(spv::OpFMul, f4, f3);
	spv::Id f6 = op.binop(spv::OpFMul, f4, op.fconst(0xbf000000u));
	spv::Id f7 = op.fma(f5, f6, op.fconst(0x3f000000u));
	spv::Id f8 = op.fma(f5, f7, f5);
	spv::Id p2 = op.cmp(spv::OpFOrdEqual, t, op.fconst(0x3f800000u));
	spv::Id f9 = op.select(p2, op.fconst(0x00000000u), f8);
	spv::Id p3 = op.cmp(spv::OpFOrdGreaterThan, t, op.fconst(0x3f0f5c29u));
	spv::Id f10 = op.select(p3, f9, t);
	spv::Id f11 = op.binop(spv::OpFMul, f10, f10);
	spv::Id f12 = op.fma(f11, op.fconst(0x3d4dd2f7u), op.fconst(0x3c99ca97u));
	spv::Id f13 = op.fma(f12, f11, op.fconst(0x3d3f90e8u));
	spv::Id f14 = op.fma(f13, f11, op.fconst(0x3d993ccfu));
	spv::Id f15 = op.fma(f14, f11, op.fconst(0x3e2aac04u));
	spv::Id f16 = op.binop(spv::OpFMul, f11, f15);
	spv::Id f17 = op.fma(f16, f10, f10);
	spv::Id f18 = op.binop(spv::OpFMul, f17, op.fconst(0xc0000000u));

	// PTX fma.rn.f32(f20, 0f3F6EE581, 0f3FD774EB, f18): exact product is
	// 0x3fc90fdb + 0xb33bbd2a. NVIDIA's Vulkan compiler folds const*const to
	// 0x3fc90fdb, so add the low part with FastTwoSum (|f18| < pi/2).
	spv::Id p2hi = op.fconst(0x3fc90fdbu);
	spv::Id fS = op.binop(spv::OpFAdd, p2hi, f18);
	spv::Id fZ = op.binop(spv::OpFSub, fS, p2hi);
	spv::Id fE = op.binop(spv::OpFSub, f18, fZ);
	spv::Id fT = op.binop(spv::OpFAdd, fE, op.fconst(0xb33bbd2au));
	spv::Id f20 = op.binop(spv::OpFAdd, fS, fT);
	spv::Id f21 = op.select(p3, f20, f17);

	// PTX setp.num: true when both operands are numbers (not NaN).
	spv::Id p4 = op.cmp(spv::OpFOrdEqual, f21, f21);
	spv::Id f22 = op.to_float(op.or_ids(op.to_uint(f21), op.and_const(op.to_uint(a), 0x80000000u)));
	spv::Id f23 = op.select(p4, f22, f21);
	// Subnormals/zero return a exactly; NVIDIA Vulkan FP ops flush denormals.
	spv::Id sub = op.cmp(spv::OpULessThan, op.to_uint(t), op.uconst(0x00800000u));
	op.select_result(instruction, sub, a, f23);
	return true;
}

bool emit_dxil_acos_nv_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	// Inline sequence matching CUDA libdevice __nv_acosf / native NVIDIA D3D12 Acos.
	// Source: driver-lab/stress/castq/i32/nv/fuel_acosf.comp (verified bit-exact on RTX 2080 Ti).
	// GLSL:
	//   t = absbits(a); f3 = fma(t, -0.5, 0.5); f4 = inversesqrt(f3);
	//   f5 = f3*f4; f6 = f4*(-0.5); f7 = fma(f5, f6, 0.5); f8 = fma(f5, f7, f5);
	//   f9 = (t==1) ? 0 : f8; p3 = t > 0.56; f10 = p3 ? f9 : t;
	//   f11 = bits(f10) | sign(a); f12 = f11*f11; f13..f17 = Horner fma;
	//   f18 = f12*f17; f19 = fma(f18, f11, f11); f20 = -f19; f21 = p3 ? f19 : f20;
	//   fS = fma_hi + f21; fZ = fS - fma_hi; fE = f21 - fZ; fT = fE + fma_lo; f23 = fS + fT;
	//   p4 = a > 0.56; f24 = p4 ? f19 : f23; f25 = f24 + f24; result = p3 ? f25 : f24;
	// Only f32 gets this path; half/double keep GLSL.std.450 Acos.
	if (!impl.options.vulpixe_math_nv || instruction->getType()->getTypeID() != llvm::Type::TypeID::FloatTyID)
		return emit_dxil_std450_unary_instruction(GLSLstd450Acos, impl, instruction);

	spv::Id float_type = impl.get_type_id(instruction->getType());
	spv::Id a = impl.get_id_for_value(instruction->getOperand(1));
	NVFloatOps op(impl, float_type);

	spv::Id t = op.abs_bits(a);
	spv::Id f3 = op.fma(t, op.fconst(0xbf000000u), op.fconst(0x3f000000u));
	spv::Id f4 = op.unary_ext(GLSLstd450InverseSqrt, f3);
	spv::Id f5 = op.binop(spv::OpFMul, f3, f4);
	spv::Id f6 = op.binop(spv::OpFMul, f4, op.fconst(0xbf000000u));
	spv::Id f7 = op.fma(f5, f6, op.fconst(0x3f000000u));
	spv::Id f8 = op.fma(f5, f7, f5);
	spv::Id p2 = op.cmp(spv::OpFOrdEqual, t, op.fconst(0x3f800000u));
	spv::Id f9 = op.select(p2, op.fconst(0x00000000u), f8);
	spv::Id p3 = op.cmp(spv::OpFOrdGreaterThan, t, op.fconst(0x3f0f5c29u));
	spv::Id f10 = op.select(p3, f9, t);
	spv::Id f11 = op.to_float(op.or_ids(op.to_uint(f10), op.and_const(op.to_uint(a), 0x80000000u)));
	spv::Id f12 = op.binop(spv::OpFMul, f11, f11);
	spv::Id f13 = op.fma(f12, op.fconst(0x3d10ecefu), op.fconst(0x3c8b1abbu));
	spv::Id f14 = op.fma(f13, f12, op.fconst(0x3cfc028cu));
	spv::Id f15 = op.fma(f14, f12, op.fconst(0x3d372139u));
	spv::Id f16 = op.fma(f15, f12, op.fconst(0x3d9993dbu));
	spv::Id f17 = op.fma(f16, f12, op.fconst(0x3e2aaac6u));
	spv::Id f18 = op.binop(spv::OpFMul, f12, f17);
	spv::Id f19 = op.fma(f18, f11, f11);
	spv::Id f20 = op.fneg(f19);
	spv::Id f21 = op.select(p3, f19, f20);

	// PTX fma.rn.f32(f23, 0f3F6EE581, 0f3FD774EB, f21): exact product is
	// 0x3fc90fdb + 0xb33bbd2a. NVIDIA's Vulkan compiler folds const*const to
	// 0x3fc90fdb, so add the low part with FastTwoSum (|f21| < 0.6 < pi/2).
	spv::Id p2hi = op.fconst(0x3fc90fdbu);
	spv::Id fS = op.binop(spv::OpFAdd, p2hi, f21);
	spv::Id fZ = op.binop(spv::OpFSub, fS, p2hi);
	spv::Id fE = op.binop(spv::OpFSub, f21, fZ);
	spv::Id fT = op.binop(spv::OpFAdd, fE, op.fconst(0xb33bbd2au));
	spv::Id f23 = op.binop(spv::OpFAdd, fS, fT);

	spv::Id p4 = op.cmp(spv::OpFOrdGreaterThan, a, op.fconst(0x3f0f5c29u));
	spv::Id f24 = op.select(p4, f19, f23);
	spv::Id f25 = op.binop(spv::OpFAdd, f24, f24);
	op.select_result(instruction, p3, f25, f24);
	return true;
}

bool emit_dxil_sinh_nv_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	// Inline sequence matching CUDA libdevice __nv_sinhf / native NVIDIA D3D12 Hsin.
	// Source: driver-lab/stress/castq/i32/nv/fuel_sinhf.comp (verified bit-exact on RTX 2080 Ti).
	// GLSL:
	//   t = absbits(a); small = !(t >= 1.0);
	//   small: f24 = a*a; f25..f27 = Horner fma; f28 = f24*f27; f29 = fma(f28, a, a);
	//          result = (bits(t) < 0x00800000) ? a : f29;
	//   big:   f7 = t*log2e; f8 = trunc(f7); f9 = absbits(f8); p3 = f9 > 126;
	//          f11 = p3 ? copysign(126, f8) : f8;
	//          f12 = fma(f11, -ln2_hi, t); f13 = fma(f11, ln2_lo, f12); f14 = f13*log2e;
	//          f15 = f11 + magic; f16 = bits(f15) << 23; f17 = exp2(f14); f18 = f17*f16;
	//          f20 = 0.125/f18; f21 = -f20; f22 = fma(f18, 2, f21);
	//          f23 = (t >= 90) ? inf : f22; result = bits(f23) | sign(a);
	//   result = small ? small_result : big_result;
	// Only f32 gets this path; half/double keep GLSL.std.450 Sinh.
	if (!impl.options.vulpixe_math_nv || instruction->getType()->getTypeID() != llvm::Type::TypeID::FloatTyID)
		return emit_dxil_std450_unary_instruction(GLSLstd450Sinh, impl, instruction);

	spv::Id float_type = impl.get_type_id(instruction->getType());
	spv::Id a = impl.get_id_for_value(instruction->getOperand(1));
	NVFloatOps op(impl, float_type);

	spv::Id t = op.abs_bits(a);
	spv::Id ge = op.cmp(spv::OpFOrdGreaterThanEqual, t, op.fconst(0x3f800000u));
	spv::Id small_cond = op.lognot(ge);

	spv::Id f24 = op.binop(spv::OpFMul, a, a);
	spv::Id f25 = op.fma(f24, op.fconst(0x363d0adau), op.fconst(0x394fff49u));
	spv::Id f26 = op.fma(f25, f24, op.fconst(0x3c08889au));
	spv::Id f27 = op.fma(f26, f24, op.fconst(0x3e2aaaabu));
	spv::Id f28 = op.binop(spv::OpFMul, f24, f27);
	spv::Id f29 = op.fma(f28, a, a);
	// Subnormals/zero return a exactly; NVIDIA Vulkan FP ops flush denormals.
	spv::Id sub = op.cmp(spv::OpULessThan, op.to_uint(t), op.uconst(0x00800000u));
	spv::Id small_result = op.select(sub, a, f29);

	spv::Id f7 = op.binop(spv::OpFMul, t, op.fconst(0x3fb8aa3bu));
	spv::Id f8 = op.unary_ext(GLSLstd450Trunc, f7);
	spv::Id f9 = op.abs_bits(f8);
	spv::Id p3 = op.cmp(spv::OpFOrdGreaterThan, f9, op.fconst(0x42fc0000u));
	spv::Id r8 = op.or_const(op.and_const(op.to_uint(f8), 0x80000000u), 0x42fc0000u);
	spv::Id f11 = op.select(p3, op.to_float(r8), f8);
	spv::Id f12 = op.fma(f11, op.fconst(0xbf317218u), t);
	spv::Id f13 = op.fma(f11, op.fconst(0x3102e308u), f12);
	spv::Id f14 = op.binop(spv::OpFMul, f13, op.fconst(0x3fb8aa3bu));
	spv::Id f15 = op.binop(spv::OpFAdd, f11, op.fconst(0x4b40007du));
	spv::Id f16 = op.to_float(op.shl_const(op.to_uint(f15), 23u));
	spv::Id f17 = op.unary_ext(GLSLstd450Exp2, f14);
	spv::Id f18 = op.binop(spv::OpFMul, f17, f16);
	spv::Id f20 = op.binop(spv::OpFDiv, op.fconst(0x3e000000u), f18);
	spv::Id f21 = op.fneg(f20);
	spv::Id f22 = op.fma(f18, op.fconst(0x40000000u), f21);
	spv::Id p4 = op.cmp(spv::OpFOrdGreaterThanEqual, t, op.fconst(0x42b40000u));
	spv::Id f23 = op.select(p4, op.fconst(0x7f800000u), f22);
	spv::Id big_result = op.to_float(op.or_ids(op.and_const(op.to_uint(a), 0x80000000u), op.to_uint(f23)));

	op.select_result(instruction, small_cond, small_result, big_result);
	return true;
}

bool emit_dxil_cosh_nv_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	// Inline sequence matching CUDA libdevice __nv_coshf / native NVIDIA D3D12 Hcos.
	// Source: driver-lab/stress/castq/i32/nv/fuel_coshf.comp (verified bit-exact on RTX 2080 Ti).
	// GLSL:
	//   t = absbits(a); f4 = t*log2e; f5 = trunc(f4); f6 = absbits(f5); p1 = f6 > 126;
	//   f8 = p1 ? copysign(126, f5) : f5;
	//   f9 = fma(f8, -ln2_hi, t); f10 = fma(f8, ln2_lo, f9); f11 = f10*log2e;
	//   f12 = f8 + magic; f13 = bits(f12) << 23; f14 = exp2(f11); f15 = f14*f13;
	//   f17 = 0.125/f15; f18 = fma(f15, 2, f17);
	//   result = (t >= 90) ? inf : f18;
	// Only f32 gets this path; half/double keep GLSL.std.450 Cosh.
	if (!impl.options.vulpixe_math_nv || instruction->getType()->getTypeID() != llvm::Type::TypeID::FloatTyID)
		return emit_dxil_std450_unary_instruction(GLSLstd450Cosh, impl, instruction);

	spv::Id float_type = impl.get_type_id(instruction->getType());
	spv::Id a = impl.get_id_for_value(instruction->getOperand(1));
	NVFloatOps op(impl, float_type);

	spv::Id t = op.abs_bits(a);
	spv::Id f4 = op.binop(spv::OpFMul, t, op.fconst(0x3fb8aa3bu));
	spv::Id f5 = op.unary_ext(GLSLstd450Trunc, f4);
	spv::Id f6 = op.abs_bits(f5);
	spv::Id p1 = op.cmp(spv::OpFOrdGreaterThan, f6, op.fconst(0x42fc0000u));
	spv::Id r3 = op.or_const(op.and_const(op.to_uint(f5), 0x80000000u), 0x42fc0000u);
	spv::Id f8 = op.select(p1, op.to_float(r3), f5);
	spv::Id f9 = op.fma(f8, op.fconst(0xbf317218u), t);
	spv::Id f10 = op.fma(f8, op.fconst(0x3102e308u), f9);
	spv::Id f11 = op.binop(spv::OpFMul, f10, op.fconst(0x3fb8aa3bu));
	spv::Id f12 = op.binop(spv::OpFAdd, f8, op.fconst(0x4b40007du));
	spv::Id f13 = op.to_float(op.shl_const(op.to_uint(f12), 23u));
	spv::Id f14 = op.unary_ext(GLSLstd450Exp2, f11);
	spv::Id f15 = op.binop(spv::OpFMul, f14, f13);
	spv::Id f17 = op.binop(spv::OpFDiv, op.fconst(0x3e000000u), f15);
	spv::Id f18 = op.fma(f15, op.fconst(0x40000000u), f17);
	spv::Id p2 = op.cmp(spv::OpFOrdGreaterThanEqual, t, op.fconst(0x42b40000u));
	op.select_result(instruction, p2, op.fconst(0x7f800000u), f18);
	return true;
}

bool emit_dxil_tanh_nv_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	// Bit-exact inline MUFU.TANH emulation (51-row table, 64-bit integer datapath).
	// Source: driver-lab/stress/castq/i32/nvt/tanh_nv.comp (verified bit-exact on RTX 2080 Ti
	// and RTX 4060 over all 2^32 inputs). DXIL input is f32: bitcast to uint32 first.
	// GLSL (tables TANH_BASE/K/Q/A/B/C and verified tanh_nv(s15)):
	// uint s15(uint v) {
	//     uint drop = 0u;
	//     drop += (v & 1u) * (v & 0x3fffu);
	//     drop += ((v >> 1u) & 1u) * ((v & 0x1fffu) << 1u);
	//     drop += ((v >> 2u) & 1u) * ((v & 0xfffu) << 2u);
	//     drop += ((v >> 3u) & 1u) * ((v & 0x7ffu) << 3u);
	//     drop += ((v >> 4u) & 1u) * ((v & 0x3ffu) << 4u);
	//     drop += ((v >> 5u) & 1u) * ((v & 0x1ffu) << 5u);
	//     drop += ((v >> 6u) & 1u) * ((v & 0xffu) << 6u);
	//     drop += ((v >> 7u) & 1u) * ((v & 0x7fu) << 7u);
	//     drop += ((v >> 8u) & 1u) * ((v & 0x3fu) << 8u);
	//     drop += ((v >> 9u) & 1u) * ((v & 0x1fu) << 9u);
	//     drop += ((v >> 10u) & 1u) * ((v & 0xfu) << 10u);
	//     drop += ((v >> 11u) & 1u) * ((v & 0x7u) << 11u);
	//     drop += ((v >> 12u) & 1u) * ((v & 0x3u) << 12u);
	//     drop += ((v >> 13u) & 1u) * ((v & 0x1u) << 13u);
	//     return (v * v - drop) >> 15u;
	// }
	//
	// uint tanh_nv(uint u) {
	//     uint sign_bits = u & 0x80000000u;
	//     uint a = u & 0x7fffffffu;
	//     bool is_nan = a > 0x7f800000u;
	//     bool is_tiny = a <= 0x3b800000u;
	//     bool is_big = a >= 0x41000000u;
	//     uint av = (is_nan || is_tiny || is_big) ? 0x3f800000u : a;
	//     int e = int(av >> 23u) - 127;
	//     uint m = av & 0x7fffffu;
	//     uint k = TANH_K[uint(e + 8)];
	//     uint seg = m >> (23u - k);
	//     uint r = 23u - k - 17u;
	//     uint l = (m >> r) & 0x1ffffu;
	//     uint row = TANH_BASE[uint(e + 8)] + seg;
	//     uint q = TANH_Q[row];
	//     uint shift = uint(int(q) + e - 23);
	//     uint64_t wq = uint64_t(0x800000u | (m & ~((1u << r) - 1u))) << shift;
	//     uint64_t d = TANH_C[row] + TANH_B[row] * uint64_t(l) + TANH_A[row] * uint64_t(s15(l >> 2u));
	//     uint64_t y = wq - d;
	//     uint ylo = uint(y);
	//     uint yhi = uint(y >> 32u);
	//     int p = (yhi != 0u) ? (32 + findMSB(yhi)) : findMSB(ylo);
	//     uint mant = uint(y >> uint(p - 23)) & 0x7fffffu;
	//     uint ex = uint(p - int(q) + 127);
	//     uint res = sign_bits | (ex << 23u) | mant;
	//     res = (is_big && !is_nan) ? (sign_bits | 0x3f800000u) : res;
	//     res = is_tiny ? u : res;
	//     res = is_nan ? 0x7fffffffu : res;
	//     return res;
	// }
	//
	// Only f32 gets this path; half/double keep GLSL.std.450 Tanh.
	if (!impl.options.vulpixe_math_nv || instruction->getType()->getTypeID() != llvm::Type::TypeID::FloatTyID)
		return emit_dxil_std450_unary_instruction(GLSLstd450Tanh, impl, instruction);

	spv::Id float_type = impl.get_type_id(instruction->getType());
	spv::Id a_float = impl.get_id_for_value(instruction->getOperand(1));
	NVTanhOps op(impl, float_type);

	static const uint32_t TANH_NV_BASE[11] = {
		0u, 1u, 2u, 3u, 5u, 7u, 11u, 15u,
		19u, 27u, 43u,
	};
	static const uint32_t TANH_NV_K[11] = {
		0u, 0u, 0u, 1u, 1u, 2u, 2u, 2u,
		3u, 4u, 3u,
	};
	static const uint32_t TANH_NV_Q[51] = {
		38u, 38u, 37u, 37u, 38u, 36u, 35u, 37u,
		36u, 36u, 37u, 36u, 34u, 37u, 37u, 36u,
		35u, 36u, 36u, 36u, 36u, 36u, 37u, 36u,
		35u, 36u, 36u, 38u, 38u, 38u, 38u, 38u,
		41u, 39u, 41u, 38u, 38u, 39u, 39u, 39u,
		39u, 37u, 39u, 37u, 37u, 37u, 37u, 35u,
		37u, 36u, 37u,
	};
	static const uint64_t TANH_NV_A[51] = {
		1ull, 6ull, 26ull, 41ull, 110ull, 159ull, 111ull, 559ull,
		338ull, 395ull, 891ull, 2069ull, 603ull, 5372ull, 5788ull, 12324ull,
		6288ull, 12076ull, 11086ull, 9823ull, 8478ull, 7144ull, 11846ull, 4842ull,
		1961ull, 3144ull, 2509ull, 7973ull, 6295ull, 4949ull, 3892ull, 3047ull,
		19104ull, 3734ull, 11680ull, 1139ull, 889ull, 1386ull, 1082ull, 842ull,
		654ull, 127ull, 394ull, 876ull, 324ull, 116ull, 44ull, 4ull,
		8ull, 2ull, 2ull,
	};
	static const uint64_t TANH_NV_B[51] = {
		0ull, 1ull, 3ull, 15ull, 71ull, 61ull, 70ull, 502ull,
		391ull, 560ull, 1515ull, 1950ull, 747ull, 8393ull, 11085ull, 13965ull,
		10081ull, 26473ull, 32525ull, 38075ull, 42985ull, 47219ull, 101571ull, 53741ull,
		28078ull, 58111ull, 59678ull, 243707ull, 247673ull, 250807ull, 253271ull, 255209ull,
		2053812ull, 515831ull, 2070756ull, 259571ull, 260138ull, 521161ull, 521851ull, 522389ull,
		522809ull, 130784ull, 523391ull, 523629ull, 524045ull, 524199ull, 524255ull, 131069ull,
		524283ull, 262143ull, 524287ull,
	};
	static const uint64_t TANH_NV_C[51] = {
		0ull, 32768ull, 163840ull, 1392640ull, 9404416ull, 5586944ull, 9412608ull, 88915968ull,
		86548480ull, 148914176ull, 470548480ull, 349241344ull, 168218624ull, 2287468544ull, 3563847680ull, 2603450368ull,
		2418900992ull, 7892205568ull, 11757125632ull, 16382656512ull, 21694283776ull, 27605303296ull, 68055302144ull, 40877555712ull,
		24039776256ull, 55568007168ull, 63287345152ull, 284765454336ull, 316968779776ull, 349637099520ull, 382672355328ull, 415996035072ull,
		3596369657853ull, 966547505152ull, 4137121349629ull, 551115063296ull, 585174712320ull, 1238601039872ull, 1306955841536ull, 1375391186944ull,
		1443889250304ull, 378109059072ull, 1581021331456ull, 412408741888ull, 481070153728ull, 549768265728ull, 618479878144ull, 171799109632ull,
		755914866688ull, 412316975104ull, 893353295872ull,
	};

	// Tables are module-scope Private constants; create them once per module, not per Htan.
	if (!impl.tanh_nv_tables[0])
	{
		impl.tanh_nv_tables[0] = make_const_u32_table(impl, "TANH_BASE", TANH_NV_BASE, 11);
		impl.tanh_nv_tables[1] = make_const_u32_table(impl, "TANH_K", TANH_NV_K, 11);
		impl.tanh_nv_tables[2] = make_const_u32_table(impl, "TANH_Q", TANH_NV_Q, 51);
		impl.tanh_nv_tables[3] = make_const_u64_table(impl, "TANH_A", TANH_NV_A, 51);
		impl.tanh_nv_tables[4] = make_const_u64_table(impl, "TANH_B", TANH_NV_B, 51);
		impl.tanh_nv_tables[5] = make_const_u64_table(impl, "TANH_C", TANH_NV_C, 51);
	}
	spv::Id tab_base = impl.tanh_nv_tables[0];
	spv::Id tab_k = impl.tanh_nv_tables[1];
	spv::Id tab_q = impl.tanh_nv_tables[2];
	spv::Id tab_a = impl.tanh_nv_tables[3];
	spv::Id tab_b = impl.tanh_nv_tables[4];
	spv::Id tab_c = impl.tanh_nv_tables[5];

	spv::Id u = op.unary(spv::OpBitcast, op.uint_type, a_float);
	spv::Id sign_bits = op.binop(spv::OpBitwiseAnd, op.uint_type, u, op.u32(0x80000000u));
	spv::Id a = op.binop(spv::OpBitwiseAnd, op.uint_type, u, op.u32(0x7fffffffu));
	spv::Id is_nan = op.cmp(spv::OpUGreaterThan, a, op.u32(0x7f800000u));
	spv::Id is_tiny = op.cmp(spv::OpULessThanEqual, a, op.u32(0x3b800000u));
	spv::Id is_big = op.cmp(spv::OpUGreaterThanEqual, a, op.u32(0x41000000u));
	spv::Id any_special = op.binop(spv::OpLogicalOr, op.bool_type,
	                               op.binop(spv::OpLogicalOr, op.bool_type, is_nan, is_tiny), is_big);
	spv::Id av = op.select(op.uint_type, any_special, op.u32(0x3f800000u), a);
	spv::Id av_sh = op.binop(spv::OpShiftRightLogical, op.uint_type, av, op.u32(23));
	spv::Id av_exp = op.unary(spv::OpBitcast, op.int_type, av_sh);
	spv::Id e = op.binop(spv::OpISub, op.int_type, av_exp, op.i32(127));
	spv::Id m = op.binop(spv::OpBitwiseAnd, op.uint_type, av, op.u32(0x7fffffu));

	spv::Id eidx = op.unary(spv::OpBitcast, op.uint_type,
	                        op.binop(spv::OpIAdd, op.int_type, e, op.i32(8)));
	spv::Id k = load_const_table_elem(impl, tab_k, op.uint_type, eidx);
	spv::Id nk = op.binop(spv::OpISub, op.uint_type, op.u32(23), k);
	spv::Id seg = op.binop(spv::OpShiftRightLogical, op.uint_type, m, nk);
	spv::Id r = op.binop(spv::OpISub, op.uint_type, nk, op.u32(17));
	spv::Id l_sh = op.binop(spv::OpShiftRightLogical, op.uint_type, m, r);
	spv::Id l = op.binop(spv::OpBitwiseAnd, op.uint_type, l_sh, op.u32(0x1ffffu));

	spv::Id eidx2 = op.unary(spv::OpBitcast, op.uint_type,
	                         op.binop(spv::OpIAdd, op.int_type, e, op.i32(8)));
	spv::Id base = load_const_table_elem(impl, tab_base, op.uint_type, eidx2);
	spv::Id row = op.binop(spv::OpIAdd, op.uint_type, base, seg);
	spv::Id q = load_const_table_elem(impl, tab_q, op.uint_type, row);

	spv::Id q_int = op.unary(spv::OpBitcast, op.int_type, q);
	spv::Id shift_i = op.binop(spv::OpISub, op.int_type,
	                           op.binop(spv::OpIAdd, op.int_type, q_int, e), op.i32(23));
	spv::Id shift_u = op.unary(spv::OpBitcast, op.uint_type, shift_i);

	spv::Id one_shl_r = op.binop(spv::OpShiftLeftLogical, op.uint_type, op.u32(1), r);
	spv::Id low_mask = op.binop(spv::OpISub, op.uint_type, one_shl_r, op.u32(1));
	spv::Id inv_mask = op.unary(spv::OpNot, op.uint_type, low_mask);
	spv::Id w_masked = op.binop(spv::OpBitwiseAnd, op.uint_type, m, inv_mask);
	spv::Id w_bits = op.binop(spv::OpBitwiseOr, op.uint_type, op.u32(0x800000u), w_masked);
	spv::Id w_bits64 = op.unary(spv::OpUConvert, op.uint64_type, w_bits);
	spv::Id wq = op.binop(spv::OpShiftLeftLogical, op.uint64_type, w_bits64, shift_u);

	spv::Id c = load_const_table_elem(impl, tab_c, op.uint64_type, row);
	spv::Id b_tab = load_const_table_elem(impl, tab_b, op.uint64_type, row);
	spv::Id l64 = op.unary(spv::OpUConvert, op.uint64_type, l);
	spv::Id bl = op.binop(spv::OpIMul, op.uint64_type, b_tab, l64);
	spv::Id c_bl = op.binop(spv::OpIAdd, op.uint64_type, c, bl);
	spv::Id a_tab = load_const_table_elem(impl, tab_a, op.uint64_type, row);
	spv::Id v = op.binop(spv::OpShiftRightLogical, op.uint_type, l, op.u32(2));
	spv::Id s15 = op.s15(v);
	spv::Id s15_64 = op.unary(spv::OpUConvert, op.uint64_type, s15);
	spv::Id as15 = op.binop(spv::OpIMul, op.uint64_type, a_tab, s15_64);
	spv::Id d = op.binop(spv::OpIAdd, op.uint64_type, c_bl, as15);

	spv::Id y = op.binop(spv::OpISub, op.uint64_type, wq, d);
	spv::Id ylo = op.unary(spv::OpUConvert, op.uint_type, y);
	spv::Id y_hi_sh = op.binop(spv::OpShiftRightLogical, op.uint64_type, y, op.u32(32));
	spv::Id yhi = op.unary(spv::OpUConvert, op.uint_type, y_hi_sh);
	spv::Id yhi_nz = op.cmp(spv::OpINotEqual, yhi, op.u32(0));
	spv::Id hi_msb = op.ext_inst(GLSLstd450FindUMsb, op.int_type, yhi);
	spv::Id hi_p = op.binop(spv::OpIAdd, op.int_type, op.i32(32), hi_msb);
	spv::Id lo_msb = op.ext_inst(GLSLstd450FindUMsb, op.int_type, ylo);
	spv::Id p = op.select(op.int_type, yhi_nz, hi_p, lo_msb);

	spv::Id p_minus_23 = op.binop(spv::OpISub, op.int_type, p, op.i32(23));
	spv::Id mant_sh = op.unary(spv::OpBitcast, op.uint_type, p_minus_23);
	spv::Id y_sh = op.binop(spv::OpShiftRightLogical, op.uint64_type, y, mant_sh);
	spv::Id y_sh_lo = op.unary(spv::OpUConvert, op.uint_type, y_sh);
	spv::Id mant = op.binop(spv::OpBitwiseAnd, op.uint_type, y_sh_lo, op.u32(0x7fffffu));

	spv::Id p_minus_q = op.binop(spv::OpISub, op.int_type, p, q_int);
	spv::Id ex_i = op.binop(spv::OpIAdd, op.int_type, p_minus_q, op.i32(127));
	spv::Id ex = op.unary(spv::OpBitcast, op.uint_type, ex_i);
	spv::Id ex_sh = op.binop(spv::OpShiftLeftLogical, op.uint_type, ex, op.u32(23));
	spv::Id res0 = op.binop(spv::OpBitwiseOr, op.uint_type, sign_bits, ex_sh);
	spv::Id res1 = op.binop(spv::OpBitwiseOr, op.uint_type, res0, mant);

	spv::Id not_nan = op.unary(spv::OpLogicalNot, op.bool_type, is_nan);
	spv::Id big_ok = op.binop(spv::OpLogicalAnd, op.bool_type, is_big, not_nan);
	spv::Id big_val = op.binop(spv::OpBitwiseOr, op.uint_type, sign_bits, op.u32(0x3f800000u));
	spv::Id res2 = op.select(op.uint_type, big_ok, big_val, res1);
	spv::Id res3 = op.select(op.uint_type, is_tiny, u, res2);
	spv::Id res4 = op.select(op.uint_type, is_nan, op.u32(0x7fffffffu), res3);

	Operation *out = impl.allocate(spv::OpBitcast, instruction, float_type);
	out->add_id(res4);
	impl.add(out);
	return true;
}

bool emit_dxil_unary_instruction(spv::Op opcode, Converter::Impl &impl, const llvm::CallInst *instruction)
{
	Operation *op = impl.allocate(opcode, instruction);
	op->add_id(impl.get_id_for_value(instruction->getOperand(1)));
	impl.add(op);
	impl.decorate_relaxed_precision(instruction->getType(), op->id, false);
	return true;
}

bool emit_saturate_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto &builder = impl.builder();
	if (!impl.glsl_std450_ext)
		impl.glsl_std450_ext = builder.import("GLSL.std.450");

	spv::Id constant_0, constant_1;

	switch (instruction->getType()->getTypeID())
	{
	case llvm::Type::TypeID::HalfTyID:
		if (impl.support_16bit_operations())
		{
			constant_0 = builder.makeFloat16Constant(0);
			constant_1 = builder.makeFloat16Constant(0x3c00);
		}
		else
		{
			constant_0 = builder.makeFloatConstant(0.0f);
			constant_1 = builder.makeFloatConstant(1.0f);
		}
		break;

	case llvm::Type::TypeID::FloatTyID:
		constant_0 = builder.makeFloatConstant(0.0f);
		constant_1 = builder.makeFloatConstant(1.0f);
		break;

	case llvm::Type::TypeID::DoubleTyID:
		constant_0 = builder.makeDoubleConstant(0.0);
		constant_1 = builder.makeDoubleConstant(1.0);
		break;

	default:
		return false;
	}

	Operation *op = impl.allocate(spv::OpExtInst, instruction);
	op->add_id(impl.glsl_std450_ext);
	op->add_literal(GLSLstd450NClamp);
	op->add_ids({ impl.get_id_for_value(instruction->getOperand(1)),
	              constant_0, constant_1 });

	impl.add(op);
	impl.decorate_relaxed_precision(instruction->getType(), op->id, false);
	return true;
}

bool emit_dot_instruction(unsigned dimensions, Converter::Impl &impl, const llvm::CallInst *instruction)
{
	if (impl.options.vulpixe_math_nv && instruction->getType()->getTypeID() == llvm::Type::TypeID::FloatTyID)
	{
		// vulpixe: native NVIDIA D3D12 computes f32 dp2/dp3/dp4 as x0*y0 followed by an FFMA chain in component
		// order (measured bit-exact on a real RTX 3050); NVIDIA's Vulkan OpDot rounds every step instead.
		auto &builder = impl.builder();
		if (!impl.glsl_std450_ext)
			impl.glsl_std450_ext = builder.import("GLSL.std.450");
		spv::Id type_id = impl.get_type_id(instruction->getType());
		Operation *acc = impl.allocate(spv::OpFMul, type_id);
		acc->add_ids({ impl.get_id_for_value(instruction->getOperand(1)),
		               impl.get_id_for_value(instruction->getOperand(1 + dimensions)) });
		impl.add(acc);
		builder.addDecoration(acc->id, spv::DecorationNoContraction);
		spv::Id sum = acc->id;
		for (unsigned i = 1; i < dimensions; i++)
		{
			Operation *f = (i + 1 == dimensions) ? impl.allocate(spv::OpExtInst, instruction)
			                                     : impl.allocate(spv::OpExtInst, type_id);
			f->add_id(impl.glsl_std450_ext);
			f->add_literal(GLSLstd450Fma);
			f->add_ids({ impl.get_id_for_value(instruction->getOperand(1 + i)),
			             impl.get_id_for_value(instruction->getOperand(1 + i + dimensions)), sum });
			impl.add(f);
			builder.addDecoration(f->id, spv::DecorationNoContraction);
			sum = f->id;
		}
		return true;
	}

	Operation *op = impl.allocate(spv::OpDot, instruction);

	spv::Id vec0_args[4] = {};
	spv::Id vec1_args[4] = {};
	for (unsigned i = 0; i < dimensions; i++)
		vec0_args[i] = impl.get_id_for_value(instruction->getOperand(1 + i));
	for (unsigned i = 0; i < dimensions; i++)
		vec1_args[i] = impl.get_id_for_value(instruction->getOperand(1 + i + dimensions));

	spv::Id vec0 = impl.build_vector(op->type_id, vec0_args, dimensions);
	spv::Id vec1 = impl.build_vector(op->type_id, vec1_args, dimensions);

	op->add_ids({ vec0, vec1 });
	impl.add(op);
	impl.decorate_relaxed_precision(instruction->getType(), op->id, false);
	return true;
}

static spv::Id clamp_bitfield_width(Converter::Impl &impl, spv::Id offset, spv::Id width)
{
	auto &builder = impl.builder();
	// D3D has well-defined behavior when width + offset overflows in bitfield instructions.
	// To get similar behavior, we just need to clamp width.
	auto *max_width_op = impl.allocate(spv::OpISub, builder.makeUintType(32));
	max_width_op->add_id(builder.makeUintConstant(32));
	max_width_op->add_id(offset);
	impl.add(max_width_op);

	auto *clamp_op = impl.allocate(spv::OpExtInst, builder.makeUintType(32));
	if (!impl.glsl_std450_ext)
		impl.glsl_std450_ext = builder.import("GLSL.std.450");
	clamp_op->add_id(impl.glsl_std450_ext);
	clamp_op->add_literal(GLSLstd450UMin);
	clamp_op->add_id(width);
	clamp_op->add_id(max_width_op->id);
	impl.add(clamp_op);
	return clamp_op->id;
}

static spv::Id mask_input(Converter::Impl &impl, const llvm::Value *value)
{
	Operation *op = impl.allocate(spv::OpBitwiseAnd, impl.get_type_id(value->getType()));
	op->add_id(impl.get_id_for_value(value));
	op->add_id(impl.builder().makeUintConstant(31));
	impl.add(op);
	return op->id;
}

bool emit_bfe_instruction(spv::Op opcode, Converter::Impl &impl, const llvm::CallInst *instruction)
{
	// SPIR-V spec doesn't say anything about masking inputs, but Ibfe/Ubfe do, so ...
	spv::Id masked_width_id = mask_input(impl, instruction->getOperand(1));
	spv::Id masked_offset_id = mask_input(impl, instruction->getOperand(2));
	masked_width_id = clamp_bitfield_width(impl, masked_offset_id, masked_width_id);

	Operation *op = impl.allocate(opcode, instruction);
	op->add_ids({ impl.get_id_for_value(instruction->getOperand(3)), masked_offset_id, masked_width_id });
	impl.add(op);
	return true;
}

bool emit_bfi_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	spv::Id masked_width_id = mask_input(impl, instruction->getOperand(1));
	spv::Id masked_offset_id = mask_input(impl, instruction->getOperand(2));
	masked_width_id = clamp_bitfield_width(impl, masked_offset_id, masked_width_id);

	spv::Id src_id = impl.get_id_for_value(instruction->getOperand(3));
	spv::Id dst_id = impl.get_id_for_value(instruction->getOperand(4));

	Operation *op = impl.allocate(spv::OpBitFieldInsert, instruction);
	op->add_ids({ dst_id, src_id, masked_offset_id, masked_width_id });
	impl.add(op);

	return true;
}

bool emit_make_double_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto &builder = impl.builder();
	if (!impl.glsl_std450_ext)
		impl.glsl_std450_ext = builder.import("GLSL.std.450");

	Operation *op = impl.allocate(spv::OpExtInst, instruction);
	op->add_id(impl.glsl_std450_ext);
	op->add_literal(GLSLstd450PackDouble2x32);

	spv::Id inputs[2];
	for (unsigned i = 0; i < 2; i++)
		inputs[i] = impl.get_id_for_value(instruction->getOperand(1 + i));
	op->add_id(impl.build_vector(builder.makeUintType(32), inputs, 2));

	impl.add(op);
	return true;
}

bool emit_split_double_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto &builder = impl.builder();
	if (!impl.glsl_std450_ext)
		impl.glsl_std450_ext = builder.import("GLSL.std.450");

	Operation *op = impl.allocate(spv::OpExtInst, instruction, builder.makeVectorType(builder.makeUintType(32), 2));
	op->add_id(impl.glsl_std450_ext);
	op->add_literal(GLSLstd450UnpackDouble2x32);
	op->add_id(impl.get_id_for_value(instruction->getOperand(1)));
	impl.add(op);
	return true;
}

bool emit_legacy_f16_to_f32_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto &builder = impl.builder();
	if (!impl.glsl_std450_ext)
		impl.glsl_std450_ext = builder.import("GLSL.std.450");

	Operation *unpack_op = impl.allocate(spv::OpExtInst, builder.makeVectorType(builder.makeFloatType(32), 2));
	unpack_op->add_id(impl.glsl_std450_ext);
	unpack_op->add_literal(GLSLstd450UnpackHalf2x16);
	unpack_op->add_id(impl.get_id_for_value(instruction->getOperand(1)));
	impl.add(unpack_op);

	// By construction, these are relaxed precision, but spams lots of unrelated shader changes,
	// and doesn't make too much sense to add ...
	//builder.addDecoration(unpack_op->id, spv::DecorationRelaxedPrecision);

	Operation *op = impl.allocate(spv::OpCompositeExtract, instruction);
	op->add_id(unpack_op->id);
	op->add_literal(0);
	impl.add(op);

	// By construction, these are relaxed precision, but spams lots of unrelated shader changes,
	// and doesn't make too much sense to add ...
	//builder.addDecoration(op->id, spv::DecorationRelaxedPrecision);

	return true;
}

bool emit_legacy_f32_to_f16_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto &builder = impl.builder();
	if (!impl.glsl_std450_ext)
		impl.glsl_std450_ext = builder.import("GLSL.std.450");

	// According to D3D11 functional spec (and implementations), this is required to be RTZ.
	// We have no obvious way of getting this behavior on a per-instruction basis,
	// and it is too expensive/complicated to implement this behavior exactly.
	// In practice, we have observed cases where this matters in HZD, but we don't really need RTZ, we just
	// need invariance to be preserved for an FP16 write and the following unpack of that expression.
	// QuantizeToFP16 ensures a baseline which works for the time being on the affected implementations.
	// - Polaris / Vega: RTZ rounding can be optimized to RTE rounding with just plain packHalf, which breaks invariance.
	// - NV: packHalf / unpackHalf pairs are optimized away, leaving full FP32 precision.
	// Ideally we'd have a PackHalf variant which takes rounding mode / denorm mode to be correct, but alas ...
	// Only do this hack when heuristics deduce it to be necessary.
	spv::Id input_id = impl.get_id_for_value(instruction->getOperand(1));

	if (impl.shader_analysis.precise_f16_to_f32_observed)
	{
		auto *quant_op = impl.allocate(spv::OpQuantizeToF16, builder.makeFloatType(32));
		quant_op->add_id(input_id);
		impl.add(quant_op);
		input_id = quant_op->id;
	}

	Operation *op = impl.allocate(spv::OpExtInst, instruction);
	op->add_id(impl.glsl_std450_ext);
	op->add_literal(GLSLstd450PackHalf2x16);

	spv::Id inputs[2] = { input_id, builder.makeFloatConstant(0.0f) };
	op->add_id(impl.build_vector(builder.makeFloatType(32), inputs, 2));
	impl.add(op);
	impl.decorate_relaxed_precision(instruction->getType(), op->id, false);
	return true;
}

bool emit_bitcast_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto *op = impl.allocate(spv::OpBitcast, instruction);
	op->add_id(impl.get_id_for_value(instruction->getOperand(1)));
	impl.add(op);
	return true;
}

static spv::Id build_bfe(Converter::Impl &impl, spv::Id value_id, unsigned offset, unsigned bits, bool sign_extend)
{
	auto &builder = impl.builder();
	auto *op = impl.allocate(sign_extend ? spv::OpBitFieldSExtract : spv::OpBitFieldUExtract, builder.makeUintType(32));
	op->add_id(value_id);
	op->add_id(builder.makeUintConstant(offset));
	op->add_id(builder.makeUintConstant(bits));
	impl.add(op);
	return op->id;
}

bool emit_i8_dot_instruction(Converter::Impl &impl, const llvm::CallInst *instruction, bool sign_extend)
{
	auto &builder = impl.builder();
	spv::Id acc = impl.get_id_for_value(instruction->getOperand(1));
	spv::Id a = impl.get_id_for_value(instruction->getOperand(2));
	spv::Id b = impl.get_id_for_value(instruction->getOperand(3));

	if (impl.options.shader_i8_dot_enabled)
	{
		builder.addExtension("SPV_KHR_integer_dot_product");
		builder.addCapability(spv::CapabilityDotProductKHR);
		builder.addCapability(spv::CapabilityDotProductInput4x8BitPackedKHR);

		// Not supposed to saturate.
		auto *dot_op = impl.allocate(sign_extend ? spv::OpSDotKHR : spv::OpUDotKHR, builder.makeUintType(32));
		dot_op->add_id(a);
		dot_op->add_id(b);
		dot_op->add_literal(spv::PackedVectorFormatPackedVectorFormat4x8BitKHR);
		impl.add(dot_op);

		auto *acc_op = impl.allocate(spv::OpIAdd, instruction);
		acc_op->add_id(acc);
		acc_op->add_id(dot_op->id);
		impl.add(acc_op);
	}
	else
	{
		for (unsigned i = 0; i < 4; i++)
		{
			spv::Id a_component = build_bfe(impl, a, 8 * i, 8, sign_extend);
			spv::Id b_component = build_bfe(impl, b, 8 * i, 8, sign_extend);
			auto *mul_op = impl.allocate(spv::OpIMul, builder.makeUintType(32));
			mul_op->add_id(a_component);
			mul_op->add_id(b_component);
			impl.add(mul_op);

			auto *add_op = impl.allocate(spv::OpIAdd, builder.makeUintType(32));
			add_op->add_id(acc);
			add_op->add_id(mul_op->id);
			acc = add_op->id;
			impl.add(add_op);
		}

		impl.rewrite_value(instruction, acc);
	}

	return true;
}

bool emit_dot2_add_half_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto &builder = impl.builder();
	spv::Id as[2], bs[2];
	as[0] = impl.get_id_for_value(instruction->getOperand(2));
	as[1] = impl.get_id_for_value(instruction->getOperand(3));
	bs[0] = impl.get_id_for_value(instruction->getOperand(4));
	bs[1] = impl.get_id_for_value(instruction->getOperand(5));

	bool precise = instruction->getMetadata("dx.precise") != nullptr;

	// V_DOT2C_F32_F16 is emitted on native drivers, and based on some reversing, the behavior is
	// acc = (float(a.x * b.x) + float(a.y * b.y)) + acc
	// - MUL in FP16
	// - FEXT to FP32
	// - FADD dot results
	// - FADD to acc
	spv::Id half_type_id = builder.makeFloatType(16);
	spv::Id float_type_id = builder.makeFloatType(32);
	spv::Id a = impl.build_vector(half_type_id, as, 2);
	spv::Id b = impl.build_vector(half_type_id, bs, 2);

	auto *dot_op = impl.allocate(spv::OpFMul, builder.makeVectorType(half_type_id, 2));
	dot_op->add_id(a);
	dot_op->add_id(b);
	impl.add(dot_op);
	if (precise)
		builder.addDecoration(dot_op->id, spv::DecorationNoContraction);

	spv::Id expanded_input = dot_op->id;
	if (impl.support_16bit_operations())
	{
		auto *extend_op = impl.allocate(spv::OpFConvert, builder.makeVectorType(float_type_id, 2));
		extend_op->add_id(expanded_input);
		impl.add(extend_op);
		expanded_input = extend_op->id;
	}

	spv::Id components[2];
	for (unsigned i = 0; i < 2; i++)
	{
		auto *extract_op = impl.allocate(spv::OpCompositeExtract, float_type_id);
		extract_op->add_id(expanded_input);
		extract_op->add_literal(i);
		impl.add(extract_op);
		components[i] = extract_op->id;
	}

	auto *dot_sum = impl.allocate(spv::OpFAdd, float_type_id);
	dot_sum->add_id(components[0]);
	dot_sum->add_id(components[1]);
	impl.add(dot_sum);
	if (precise)
		builder.addDecoration(dot_sum->id, spv::DecorationNoContraction);

	auto *acc_op = impl.allocate(spv::OpFAdd, instruction);
	acc_op->add_id(impl.get_id_for_value(instruction->getOperand(1)));
	acc_op->add_id(dot_sum->id);
	impl.add(acc_op);
	if (precise)
		builder.addDecoration(acc_op->id, spv::DecorationNoContraction);

	// This opcode requires native FP16, so RelaxedPrecision is useless.

	return true;
}

bool emit_unpack4x8_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto &builder = impl.builder();
	builder.addCapability(spv::CapabilityInt8);

	auto *bitcast_op = impl.allocate(spv::OpBitcast, builder.makeVectorType(builder.makeUintType(8), 4));
	bitcast_op->add_id(impl.get_id_for_value(instruction->getOperand(2)));
	impl.add(bitcast_op);

	uint32_t signed_expand;
	if (!get_constant_operand(instruction, 1, &signed_expand))
		return false;

	auto *element_type = instruction->getType()->getStructElementType(0);
	spv::Id result_type = builder.makeVectorType(impl.get_type_id(element_type), 4);

	auto *expand_op = impl.allocate(signed_expand ? spv::OpSConvert : spv::OpUConvert,
	                                instruction, result_type);
	expand_op->add_id(bitcast_op->id);
	impl.add(expand_op);

	return true;
}

bool emit_pack4x8_instruction(Converter::Impl &impl, const llvm::CallInst *instruction)
{
	auto &builder = impl.builder();
	builder.addCapability(spv::CapabilityInt8);

	auto *element_type = instruction->getOperand(2)->getType();
	spv::Id uint_type = impl.get_type_id(element_type);

	uint32_t clamp_op_literal;
	if (!get_constant_operand(instruction, 1, &clamp_op_literal))
		return false;

	spv::Id elements[4];
	for (unsigned i = 0; i < 4; i++)
		elements[i] = impl.get_id_for_value(instruction->getOperand(2 + i));

	spv::Id vec_id = impl.build_vector(uint_type, elements, 4);
	if (clamp_op_literal != 0)
	{
		// Signed saturate with u8 range or s8 range.
		if (!impl.glsl_std450_ext)
			impl.glsl_std450_ext = builder.import("GLSL.std.450");

		spv::Id lo_id, hi_id;
		if (element_type->getIntegerBitWidth() == 16)
		{
			lo_id = builder.makeInt16Constant(clamp_op_literal == 1 ? 0 : -128);
			hi_id = builder.makeInt16Constant(clamp_op_literal == 1 ? 255 : 127);
		}
		else
		{
			lo_id = builder.makeIntConstant(clamp_op_literal == 1 ? 0 : -128);
			hi_id = builder.makeIntConstant(clamp_op_literal == 1 ? 255 : 127);
		}

		Vector<spv::Id> lo_ids = { lo_id, lo_id, lo_id, lo_id };
		Vector<spv::Id> hi_ids = { hi_id, hi_id, hi_id, hi_id };

		spv::Id int_type = builder.makeIntType(element_type->getIntegerBitWidth());
		spv::Id int4_type = builder.makeVectorType(int_type, 4);
		lo_id = builder.makeCompositeConstant(int4_type, lo_ids);
		hi_id = builder.makeCompositeConstant(int4_type, hi_ids);

		auto *clamp_op = impl.allocate(spv::OpExtInst, int4_type);
		clamp_op->add_id(impl.glsl_std450_ext);
		clamp_op->add_literal(GLSLstd450SClamp);
		clamp_op->add_id(vec_id);
		clamp_op->add_id(lo_id);
		clamp_op->add_id(hi_id);
		impl.add(clamp_op);
		vec_id = clamp_op->id;
	}

	auto *narrow_op = impl.allocate(spv::OpUConvert, builder.makeVectorType(builder.makeUintType(8), 4));
	narrow_op->add_id(vec_id);
	impl.add(narrow_op);

	auto *bitcast_op = impl.allocate(spv::OpBitcast, instruction);
	bitcast_op->add_id(narrow_op->id);
	impl.add(bitcast_op);

	return true;
}

} // namespace dxil_spv
