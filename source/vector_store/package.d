module vector_store;

public import vector_store.flat;
public import vector_store.metric;

unittest
{
	auto idx = FlatIndex(4);
	idx.add([1f, 0, 0, 0]);
	idx.add([0f, 1, 0, 0]);
	auto hits = idx.searchTopK([1f, 0, 0, 0], 1);
	assert(hits.length == 1);
	assert(hits[0].index == 0);
	assert(cosineSimilarity([1f, 0, 0], [1f, 0, 0]) > 0.99f);
}
