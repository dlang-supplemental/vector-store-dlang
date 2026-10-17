module vector_store.flat;

import vector_store.metric : cosineSimilarity;

import std.algorithm : sort;
import std.bitmanip : littleEndianToNative, nativeToLittleEndian;
import std.exception : enforce;

/++
On-disk layout (little-endian):

* 8 bytes magic `HYBRIDVS`
* u32 version: `1` = float32 rows, `2` = scalar-quantized uint8 (sq8) rows
* u32 dim
* u32 count
* version 1: `count * dim` float32 values, row-major
* version 2: float32 min, float32 max, then `count * dim` uint8 values.
  Dequantized as `min + (q / 255) * (max - min)`.

In memory the index always stores float32. sq8 is applied only while saving
and expanded again on load. `storage` is preserved so a later save keeps sq8.
+/
enum Storage : uint
{
	f32 = 1,
	sq8 = 2,
}

struct SearchHit
{
	size_t index;
	float score;
}

struct FlatIndex
{
	uint dim;
	Storage storage = Storage.f32;
	float[] vectors;

	this(uint dim, Storage storage = Storage.f32)
	{
		enforce(dim > 0, "FlatIndex: dim must be > 0");
		enforce(storage == Storage.f32 || storage == Storage.sq8,
			"FlatIndex: unknown storage");
		this.dim = dim;
		this.storage = storage;
	}

	size_t count() const pure @safe nothrow
	{
		return dim == 0 ? 0 : vectors.length / dim;
	}

	void add(const(float)[] row)
	{
		enforce(dim > 0, "FlatIndex: dim must be > 0");
		enforce(row.length == dim, "FlatIndex.add: dimension mismatch");
		vectors.reserve(vectors.length + dim);
		foreach (x; row)
			vectors ~= x;
	}

	/// Brute-force cosine search. Higher score is closer. Ties break toward a lower row index.
	SearchHit[] searchTopK(const(float)[] query, size_t k) const
	{
		enforce(query.length == dim, "FlatIndex.searchTopK: dimension mismatch");
		if (k == 0 || count == 0)
			return [];
		SearchHit[] hits;
		hits.reserve(count);
		foreach (size_t i; 0 .. count)
		{
			auto row = vectors[i * dim .. (i + 1) * dim];
			hits ~= SearchHit(i, cosineSimilarity(query, row));
		}
		hits.sort!((a, b) => a.score > b.score || (a.score == b.score && a.index < b.index));
		if (hits.length > k)
			hits.length = k;
		return hits;
	}

	void save(string path) const
	{
		import std.file : write;

		write(path, toBytes());
	}

	static FlatIndex load(string path)
	{
		import std.file : read;

		auto bytes = cast(const(ubyte)[]) read(path);
		return fromBytes(bytes);
	}

	ubyte[] toBytes() const pure
	{
		ubyte[] out_;
		out_ ~= cast(ubyte[]) "HYBRIDVS";
		putU32(out_, cast(uint) storage);
		putU32(out_, dim);
		auto n = count;
		enforce(n <= uint.max, "FlatIndex.save: count does not fit in u32");
		putU32(out_, cast(uint) n);

		if (storage == Storage.f32)
		{
			foreach (x; vectors)
				putF32(out_, x);
			return out_;
		}

		float minv = 0;
		float maxv = 0;
		if (vectors.length)
		{
			minv = vectors[0];
			maxv = vectors[0];
			foreach (x; vectors[1 .. $])
			{
				if (x < minv)
					minv = x;
				if (x > maxv)
					maxv = x;
			}
		}
		putF32(out_, minv);
		putF32(out_, maxv);
		float span = maxv - minv;
		foreach (x; vectors)
		{
			ubyte q = 0;
			if (span != 0)
			{
				float t = (x - minv) / span;
				if (t < 0)
					t = 0;
				if (t > 1)
					t = 1;
				q = cast(ubyte) (t * 255f + 0.5f);
			}
			out_ ~= q;
		}
		return out_;
	}

	static FlatIndex fromBytes(const(ubyte)[] bytes)
	{
		enforce(bytes.length >= 20, "HYBRIDVS: truncated header");
		enforce(bytes[0 .. 8] == cast(const(ubyte)[]) "HYBRIDVS", "HYBRIDVS: bad magic");
		size_t i = 8;
		auto ver = takeU32(bytes, i);
		auto dim = takeU32(bytes, i);
		auto n = takeU32(bytes, i);
		enforce(ver == Storage.f32 || ver == Storage.sq8, "HYBRIDVS: unknown version");
		enforce(dim > 0, "HYBRIDVS: dim must be > 0");
		enforce(n == 0 || dim <= size_t.max / n, "HYBRIDVS: dimensions overflow");

		FlatIndex idx = FlatIndex(dim, cast(Storage) ver);
		size_t cells = cast(size_t) n * dim;
		idx.vectors.reserve(cells);

		if (ver == Storage.f32)
		{
			enforce(bytes.length == 20 + cells * 4, "HYBRIDVS: unexpected float payload length");
			foreach (_; 0 .. cells)
				idx.vectors ~= takeF32(bytes, i);
			return idx;
		}

		enforce(bytes.length >= 28, "HYBRIDVS: truncated sq8 scale");
		float minv = takeF32(bytes, i);
		float maxv = takeF32(bytes, i);
		enforce(bytes.length == 28 + cells, "HYBRIDVS: unexpected sq8 payload length");
		float span = maxv - minv;
		foreach (_; 0 .. cells)
		{
			enforce(i < bytes.length, "HYBRIDVS: truncated sq8 row");
			float q = bytes[i++];
			idx.vectors ~= minv + (q / 255f) * span;
		}
		return idx;
	}
}

private void putU32(ref ubyte[] out_, uint v) pure
{
	out_ ~= nativeToLittleEndian(v)[];
}

private void putF32(ref ubyte[] out_, float v) pure
{
	uint bits = *cast(uint*) &v;
	putU32(out_, bits);
}

private uint takeU32(const(ubyte)[] bytes, ref size_t i) pure
{
	enforce(i + 4 <= bytes.length, "HYBRIDVS: truncated u32");
	ubyte[4] buf;
	buf[] = bytes[i .. i + 4];
	auto v = littleEndianToNative!uint(buf);
	i += 4;
	return v;
}

private float takeF32(const(ubyte)[] bytes, ref size_t i) pure
{
	uint bits = takeU32(bytes, i);
	return *cast(float*) &bits;
}

unittest
{
	auto idx = FlatIndex(2);
	idx.add([1f, 0]);
	idx.add([0f, 1]);
	idx.add([1f, 1]);
	auto hits = idx.searchTopK([1f, 0], 2);
	assert(hits.length == 2);
	assert(hits[0].index == 0);
	assert(hits[0].score > hits[1].score);

	auto bytes = idx.toBytes();
	assert(bytes[0 .. 8] == cast(ubyte[]) "HYBRIDVS");
	auto loaded = FlatIndex.fromBytes(bytes);
	assert(loaded.count == 3);
	assert(loaded.dim == 2);
	auto again = loaded.searchTopK([0f, 1], 1);
	assert(again[0].index == 1);
}

unittest
{
	import std.file : deleteme;
	import std.math : abs;

	auto idx = FlatIndex(3, Storage.sq8);
	idx.add([0.25f, -1f, 0.5f]);
	idx.add([1f, 0f, -0.5f]);
	auto path = deleteme();
	idx.save(path);
	auto loaded = FlatIndex.load(path);
	assert(loaded.storage == Storage.sq8);
	assert(loaded.count == 2);
	assert(loaded.dim == 3);
	assert(abs(loaded.vectors[0] - 0.25f) < 0.02f);
	auto hits = loaded.searchTopK([1f, 0, -0.5f], 1);
	assert(hits[0].index == 1);
}
