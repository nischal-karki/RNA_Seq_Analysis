from pydeseq2.ds import DeseqDataSet, DeseqStats
from itertools import product
from pandas import DataFrame, MultiIndex, Categorical

def gen_vst(data: DeseqDataSet | DataFrame, design_factors: str | list[str]=None):
    """
    Generate variance-stabilized transformed (VST) counts from RNA-seq data.

    This function takes either a `DeseqDataSet` or a `DataFrame` as input and 
    returns a DataFrame of VST counts. If the input is a `DataFrame`, it is 
    first converted to a `DeseqDataSet` using the `gen_dds` function.

    Parameters:
        data (DeseqDataSet | DataFrame): The input data, either as a `DeseqDataSet` 
            or a `DataFrame`. If a `DataFrame` is provided, it will be converted 
            to a `DeseqDataSet`.
        design_factors (str | list[str], optional): The design factors to use 
            when creating the `DeseqDataSet` from a `DataFrame`. This parameter 
            is ignored if the input is already a `DeseqDataSet`.

    Returns:
        DataFrame: A DataFrame containing the variance-stabilized transformed 
        counts. The index and columns of the DataFrame may be converted to 
        MultiIndex if they are joined with underscores in the input data.

    Raises:
        ValueError: If the input data is neither a `DeseqDataSet` nor a `DataFrame`.

    Notes:
        - The `vst` method is applied to the `DeseqDataSet` with `use_design=True`.
        - If the `index_joined_with_underscores` or `columns_joined_with_underscores` 
            attributes of the `DeseqDataSet` are True, the index and/or columns of 
            the resulting DataFrame are split into MultiIndex.

    Example:
        vst_counts = gen_vst(data, design_factors=["condition", "batch"])
    """
    dds = data
    if isinstance(data, DataFrame):
        dds = gen_dds(data, design_factors=design_factors, fit=False)
    elif not isinstance(data, DeseqDataSet):
        raise ValueError("Input must be a DeseqDataSet or DataFrame")
    dds.vst(use_design=True)
    vst_counts = dds.to_df("vst_counts").T
    if dds.index_joined_with_underscores:
        new_index = MultiIndex.from_tuples(
            tuple(i.split("__")) for i in vst_counts.index
        )
        vst_counts.index = new_index
    if dds.columns_joined_with_underscores:
        new_columns = MultiIndex.from_tuples(
            tuple(i.split("__")) for i in vst_counts.columns
        )
        vst_counts.columns = new_columns
    return vst_counts

def gen_dds(counts_df: DataFrame, design_factors: str | list[str], combined: bool = True, metadata: DataFrame = None, fit: bool = True):
    """
    Generate a DESeq2 dataset (dds) from a counts DataFrame and metadata.

    This function creates a DESeq2 dataset object using the provided counts DataFrame and design factors.
    It allows for combining multiple design factors into a single factor or specifying interaction terms
    between multiple factors. The dataset can optionally be fitted using DESeq2.

    Args:
        counts_df (DataFrame): A pandas DataFrame containing count data. Rows represent samples, and columns represent features.
        design_factors (str | list[str]): A string or list of strings representing the design factors (column names in the index of counts_df).
                                          If `combined` is True, this must be a list of column names to combine into a single factor.
        combined (bool, optional): Whether to combine the design factors into a single factor. Defaults to True.
        fit (bool, optional): Whether to fit the DESeq2 model on the dataset. Defaults to True.

    Returns:
        DeseqDataSet: A DESeq2 dataset object with the specified design and metadata.

    Raises:
        ValueError: If `combined` is True and `design_factors` is not a list of column names.

    Notes:
        - The counts DataFrame is transposed, and its index and columns are processed to ensure compatibility with DESeq2.
        - Metadata is extracted from the index of the counts DataFrame and converted to categorical variables.
        - For more complex analysis please provide metadata yourself and pass the design_factors as a string variable.
        - The design formula is constructed based on the `design_factors` and `combined` parameters.
        - By default design_factors are assigned for every factor combination.
        - The function attempts to preserve the original index and column structure of the counts DataFrame.

    Example:
        >>> dds = gen_dds(counts_df, design_factors=["Treatment", "Time"], combined=True, fit=True)
    """
    counts = counts_df.T.copy()
    if metadata is None:
        metadata = counts.index.to_frame(index=False)
        for col in metadata:
            metadata[col] = Categorical(values=metadata[col], categories=metadata[col].unique(), ordered=True)
    
    if combined and isinstance(design_factors, list):
        metadata["Combined"] = metadata[design_factors].apply(lambda x: " X ".join(x.astype(str)), axis=1)
        design = "~Combined"
    elif combined:
        raise ValueError("design_factors must be a list of column names in the counts_df index for combining")
    else:
        if isinstance(design_factors, str):
            design = f"~{design_factors}"
        elif isinstance(design_factors, list):
            design = "~" + " + ".join(design_factors) + " + " + " + ".join([f"{a}:{b}" for i, a in enumerate(design_factors) for b in design_factors[i+1:]])
    counts.index = counts.index.map( lambda x: x if isinstance(x,str) else "__".join(str(y) for y in x) )
    counts.columns = counts.columns.map( lambda x: x if isinstance(x,str) else "__".join(str(y) for y in x) )
    counts = counts.fillna(0).astype(int)
    metadata.index = counts.index
    dds = DeseqDataSet(
        counts=counts,
        metadata=metadata,
        design = design,
        size_factors_fit_type="poscounts",
        fit_type="parametric",
        min_replicates=2,
        n_cpus=75,
        quiet=True
    )
    if fit:
        dds.deseq2()
    try:
        dds.index_joined_with_underscores = all( counts.index == counts_df.index )
        dds.columns_joined_with_underscores = all( counts.columns == counts_df.columns )
    except ValueError:
        dds.index_joined_with_underscores = True
        dds.columns_joined_with_underscores = True
    return dds

def get_l2fc(data: DataFrame | DeseqDataSet | DeseqStats, compare: list[str] | list[tuple[str,str]] | None = None, compare_level: str | list[str]="Combined", **gen_dds_kwargs):
    """
    Calculate log2 fold change (L2FC) for RNA-seq data using DESeq2.
    This function computes the log2 fold change for RNA-seq data, supporting
    multiple input types (DataFrame, DeseqDataSet, or DeseqStats). It allows
    for comparisons between groups or levels specified in the input.
    Args:
        data (DataFrame | DeseqDataSet | DeseqStats): Input data for analysis.
            - DataFrame: A counts DataFrame with samples as columns and genes as rows.
            - DeseqDataSet: A DESeq2 dataset object.
            - DeseqStats: A DESeq2 results object.
        compare (list[str] | list[tuple[str, str]] | None, optional): 
            Groups or levels to compare. If None, comparisons are inferred.
            - For DataFrame: A list of group names or tuples of group pairs.
            - For DeseqDataSet: A list of group names or tuples of group pairs.
            - For DeseqStats: Not used.
        compare_level (str | list[str], optional): 
            The factor or factors to use for comparison. Defaults to "Combined".
            - "Combined": Use combined levels for comparison.
            - str: A single factor name.
            - list[str]: A list of factor names.
        **gen_dds_kwargs: Additional keyword arguments for `gen_dds` function.
            - combined (bool): Whether to use combined levels. Defaults to True if `compare_level` is "Combined".
            - design_factors (str | list[str]): Design factors for DESeq2 analysis.
            - metadata (DataFrame): Metadata for DESeq2 dataset creation.
    Returns:
        dict | DataFrame: 
            - If `data` is a DataFrame or DeseqDataSet, returns a dictionary of L2FC results.
            - If `data` is a DeseqStats object, returns a DataFrame of results.
    Raises:
        ValueError: If input data type is not supported.
    Notes:
        - When `data` is a DataFrame, the function generates a DeseqDataSet using `gen_dds`.
        - When `data` is a DeseqDataSet, the function computes L2FC for specified comparisons.
        - When `data` is a DeseqStats object, the function returns the results DataFrame.
    Example:
        # Example usage with a DataFrame
        l2fc_results = get_l2fc(counts_df, compare=["Group1", "Group2"], compare_level="Condition")
        # Example usage with a DeseqDataSet
        l2fc_results = get_l2fc(dds, compare=[("Group1", "Group2")], compare_level="Condition")
    """
    if isinstance(data, DataFrame):
        combined = gen_dds_kwargs.get("combined", compare_level=="Combined")
        design_factors = gen_dds_kwargs.get("design_factors", compare_level)
        dds = gen_dds(
            counts_df=data,        
            design_factors=design_factors,
            combined=combined,
            fit=True
        )
        if compare_level == "Combined" and compare is None:
            compare = list( map( " X ".join, product([data.columns[l] for l in compare_level]) ) )
        return get_l2fc( dds, compare, compare_level )
    
    if isinstance(data, DeseqDataSet):
        if isinstance(compare_level, list):
            return {level:get_l2fc(data, compare, level) for level in compare_level}
        res = {}
        if isinstance(compare[0], str):
            for i in range(len(compare)-1):
                for j in range(i, len(compare)):
                    contrast = [compare_level, compare[i], compare[j]]
                    ds = DeseqStats(data, contrast, quiet=True)
                    res[f"{compare[i]} vs {compare[j]}"] = get_l2fc(ds)
        else:
            for c1, c2 in compare:
                contrast = [compare_level, c1, c2]
                ds = DeseqStats(data, contrast, quiet=True)
                res[f"{c1} vs {c2}"] = get_l2fc(ds)
        return res

    data.summary()
    return data.results_df
    
