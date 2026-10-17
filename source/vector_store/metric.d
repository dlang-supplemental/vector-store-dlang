module vector_store.metric;

import std.math : sqrt;

/++
Cosine similarity of two equal-length vectors, in [-1, 1].

Returns 0 when either vector is empty or has zero magnitude.
Throws if the lengths differ.
+/
float cosineSimilarity(const(float)[] a, const(float)[] b) pure @safe
{
	if (a.length != b.length)
		throw new Exception("cosineSimilarity: dimension mismatch");
	if (a.length == 0)
		return 0;

	double dot = 0;
	double na = 0;
	double nb = 0;
	foreach (i; 0 .. a.length)
	{
		double x = a[i];
		double y = b[i];
		dot += x * y;
		na += x * x;
		nb += y * y;
	}
	if (na == 0 || nb == 0)
		return 0;
	return cast(float) (dot / (sqrt(na) * sqrt(nb)));
}

unittest
{
	import std.math : abs;

	assert(abs(cosineSimilarity([1f, 0], [1f, 0]) - 1f) < 1e-5);
	assert(abs(cosineSimilarity([1f, 0], [0f, 1]) - 0f) < 1e-5);
	assert(abs(cosineSimilarity([1f, 0], [-1f, 0]) - (-1f)) < 1e-5);
	assert(cosineSimilarity([0f, 0], [1f, 2]) == 0);
	assert(cosineSimilarity(cast(float[]) [], cast(float[]) []) == 0);
}
