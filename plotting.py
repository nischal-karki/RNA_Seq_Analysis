from matplotlib import pyplot
from matplotlib.axes import Axes
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA
from pandas import DataFrame
from numpy import log10, logical_and, iterable, ndarray, load, savez
from scipy.stats import combine_pvalues
from sys import stdout
from upsetplot import UpSet, from_contents
from fastcluster import linkage
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import optimal_leaf_ordering
from sklearn.preprocessing import StandardScaler
from seaborn import clustermap
from os.path import exists

aureo_colors = {
    line:color 
    for line,color in zip(
        ["WT", "aureo2", "aureo3", "aureo4", "aureo2.aureo4", "aureo2.aureo3"],
        ['#111111', '#377eb8', '#ff7f00', '#4daf4a', '#f781bf', '#a65628', '#984ea3', '#999999', '#e41a1c', '#dede00']
    )
}

def make_subplots_mosaic(sample, axes=None, return_square_grid=False, **subplot_mosaic_kwargs):
    """
    Creates a mosaic of subplots for the given sample.
    Parameters:
    -----------
    sample : list
        A list of sample names to create subplots for.
    axes : matplotlib.axes.Axes or dict, optional
        If provided, either a single matplotlib Axes object or a dictionary 
        mapping sample names to Axes objects. If a dictionary is provided, 
        it must have string keys and matplotlib Axes values.
    return_square_grid : bool, optional
        If True, returns the square grid layout along with the axes. Default is False.
    **subplot_mosaic_kwargs : dict
        Additional keyword arguments to pass to `pyplot.subplot_mosaic`.
    Returns:
    --------
    axes : dict
        A dictionary mapping sample names to their corresponding Axes objects.
    sq_grid : list of lists, optional
        The square grid layout of the subplots. Only returned if `return_square_grid` is True.
    Notes:
    ------
    - If `axes` is provided and is a valid dictionary of Axes, it is returned as is.
    - If `axes` is not provided, a square grid layout is calculated based on the 
      number of samples, and subplots are created using `pyplot.subplot_mosaic`.
    - Empty rows in the square grid are removed before creating the subplots.
    """
    if isinstance(sample, str):
        sample = [sample]
    if axes is not None:
        if isinstance(axes,pyplot.matplotlib.axes.Axes):
            return {sample[0]:axes}
                
    sq_grid = 1
    while sq_grid**2 < len(sample):
        sq_grid += 1
    sq_grid = [ [None for i in range(sq_grid)] for i in range(sq_grid)]

    for i, name in enumerate(sample):
        a,b = i//len(sq_grid), i%len(sq_grid)
        sq_grid[a][b] = name
    for a in sq_grid:
        if all( [b is None for b in a]):
            sq_grid.remove(a)
    if not (isinstance(axes, dict) and all(isinstance(k, str) and isinstance(v, pyplot.matplotlib.axes.Axes) for k, v in axes.items())):
        fig, axes = pyplot.subplot_mosaic(sq_grid, **subplot_mosaic_kwargs)
    if return_square_grid:
        return axes, sq_grid
    return axes


class add_points_while_circling:
    def __init__(self, axes: Axes, color_dict, samples_in_group, label_rep=False):
        self.x = {}
        self.y = {}
        self.ax = axes
        self.scatter = axes.scatter(None,None)
        self.color_dict = color_dict
        if isinstance(samples_in_group, int):
            samples_in_group = { group: samples_in_group for group in color_dict.keys() }
        self.samples_in_group = samples_in_group
        self.ellipses = []
        self.label_rep = label_rep

    def __call__(self, x,y, col_name, marker="o", text_label=None):
        if self.label_rep:
            if text_label is None:
                raise ValueError("text_label must be provided when label_rep is True")
        if isinstance(col_name,str):
            self.ax.scatter(x,y,color=self.color_dict[col_name],alpha=0.7, label=col_name, marker=marker)
            if self.label_rep:
                self.ax.text(x,y, col_name, fontsize=8, ha='center', va='center')
            return
        if all( s == 1 for s in self.samples_in_group.values() ):
            self.ax.scatter(x,y,color=self.color_dict[col_name],alpha=0.7, label=" ".join( col_name ), marker=marker)
            if self.label_rep:
                self.ax.text(x,y, col_name, fontsize=8, ha='center', va='center')
            return
        
        self.x.setdefault(col_name,[]).append(x)
        self.y.setdefault(col_name,[]).append(y)
        if self.label_rep:
            self.ax.text(x,y, text_label, fontsize=8, ha='center', va='center')
        
        if len(self.x[col_name]) == self.samples_in_group[col_name] :
            x,y = self.x.pop(col_name), self.y.pop(col_name)
            scat = self.ax.scatter(x,y, color=self.color_dict[col_name], label=" ".join(col_name), marker=marker, alpha=0.7)
            marker_size = scat.get_sizes()[0]**0.5 / 2 * scat.figure.dpi / 72

            center = (max(x) + min(x))/2, (max(y) + min (y))/2
            width = (max(x) - min(x))
            height = (max(y) - min (y))
            self.ellipses.append( (center,width,height,marker_size, self.color_dict[col_name]) )
    
    def finalize(self):
        inv = self.ax.transData.inverted().transform
        for center, width, height, marker_size, color in self.ellipses:
            offset = abs( inv((0,0)) - inv((marker_size, marker_size)) )
            self.ax.add_patch(
                Ellipse(center, width+offset[0]*5, height+offset[1]*5, edgecolor=color, facecolor='none', linestyle='--', alpha=0.7)
            )
            
class pca:
    def __init__(self, data_df: DataFrame, name=None):
        data = data_df.T
        self.pca = PCA().fit( data  )
        self.result = self.pca.transform( data )
        self.data = data_df
        self.data_annotations = data_df.columns.to_frame()
        for i in range(self.result.shape[1]):
            self.__dict__[f'PC{i+1}_feature_importance'] = lambda *x: self._feature_importance(i+1, *x)
    
    def biplot(self, ax: Axes=None, groups=None, color_dict={}, marker_dict={}, label_rep=False):
        if ax is None:
            ax = pyplot.figure().add_subplot()
        
        if groups:
            samples_per_group = {group:length for group, length in zip(self.data_annotations.groupby(level=groups).groups, self.data_annotations.groupby(level=groups).count().iloc[:,0])}
        else:
            samples_per_group = 1
            
        add_point = add_points_while_circling(ax, color_dict, samples_per_group, label_rep)
        for col_name, values in zip( self.data.columns, self.result ):
            new_col_name = [ col_name[:i] for i in range(len(col_name)) if col_name[:i] in samples_per_group ][0] if groups else col_name
            text_label = None
            if label_rep:
                text_label = [ col_name[i:] for i in range(len(col_name)) if col_name[:i] in samples_per_group ][0] 
                text_label = " ".join( map(str, text_label) ) 
            # print(values[0], values[1], new_col_name, marker_dict[new_col_name], text_label)
            add_point(values[0], values[1], new_col_name, marker_dict[new_col_name], text_label=text_label)
        add_point.finalize()
        ax.set_title("PCA Biplot")
        ax.set_xlabel(f"PC1 ({self.pca.explained_variance_ratio_[0]*100:.2f}%)")
        ax.set_ylabel(f"PC2 ({self.pca.explained_variance_ratio_[1]*100:.2f}%)")
        ax.legend(bbox_to_anchor=(-0.5, 0.5), loc='center right', borderaxespad=0.)

    def screeplot(self, ax: Axes=None):
        if ax is None:
            ax = pyplot.figure().add_subplot()
        ax.plot(range(1, len(self.pca.explained_variance_ratio_) + 1), self.pca.explained_variance_ratio_.cumsum(), marker='o')
        ax.set_title('Scree Plot')
        ax.set_xlabel('Principal Component')
        ax.set_ylabel('Cumulative Explained Variance Ratio')
        ax.grid()
    
    def _feature_importance(self, pc, n_plotted=10, ax: Axes=None):
        if ax is None:
            ax = pyplot.figure().add_subplot()
        feature_importance = abs( self.pca.components_[pc-1] )
        sorted_indices = feature_importance.argsort()[::-1]
        sorted_features = self.data.index[sorted_indices]
        sorted_importance = self.pca.components_[pc-1, sorted_indices]
        ax.bar(sorted_features[:n_plotted], sorted_importance[:n_plotted])
        ax.set_title('Feature Importance for PC1')
        ax.set_xlabel('Features')
        ax.set_ylabel('Magnitude')
        ax.set_xticklabels(sorted_features, rotation=90)
        return sorted_features

def plot_volcano(l2fc, padj, threshold = 0.05, sample=None, axes=None, fname=None, show_highest=False ):
    sq_grid = None
    if sample is None:
        try:
            sample = l2fc.columns
        except:
            sample = [""]
    if isinstance(sample,str):
        sample = [sample]
        axes = make_subplots_mosaic(sample, axes)
    else:
        try:
            axes, sq_grid = make_subplots_mosaic(sample, axes=axes, return_square_grid=True, dpi=300, sharex=True, sharey=True)
        except ValueError:
            axes = make_subplots_mosaic(sample, axes=axes, return_square_grid=False, dpi=300, sharex=True, sharey=True)
    
    fig = pyplot.gcf()
    for s in sample:
        try:
            padj_filter = padj[s] < threshold
            x = l2fc[s][padj_filter]
            y = -log10( padj[s][padj_filter] )
        except:
            padj_filter = padj < threshold
            x = l2fc[padj_filter]
            y = -log10( padj[padj_filter] )
        axes[s].scatter(x,y, c="darkred", alpha=0.5, s=1)
        if show_highest:
            axes[s].text(  x[y==max(y)] * 1.1, max(y) * 0.9, x[y==max(y)].index[0] )

        try:
            padj_filter = padj[s] > threshold
            x = l2fc[s][padj_filter]
            y = -log10( padj[s][padj_filter] )
        except:
            padj_filter = padj > threshold
            x = l2fc[padj_filter]
            y = -log10( padj[padj_filter] )
        axes[s].scatter(x,y, c="grey", alpha=0.5, s=1)
        axes[s].set_title(s)
    if sq_grid:
        [ axes[sq_grid[i][0]].set_ylabel(r"$\mathrm{-log_{10}(p_{adj})}$") for i in range(0,len(sq_grid)) ]
        [ axes[name].set_xlabel(r"$\mathrm{log_2(Fold Change)}$") for name in sq_grid[-1] ]
    pyplot.tight_layout()
    if fname:
        fig.savefig(fname,transparent=True, metadata={"Identifier":fname})
        pyplot.close()

def __plot_upset__(upset_dict, **kwargs):
    if kwargs.get("fig", None) is not None:
        fig = kwargs.pop("fig", None)
    else:
        fig = pyplot.figure(dpi=300)
    upset_data = from_contents(upset_dict)
    for plot_type, data in kwargs.items():
        for label, series in data.items():
            upset_data[label] = upset_data["id"].map( series )
    upset = UpSet(
        upset_data,
        show_counts='%0.0f',
        facecolor="black",
        sort_categories_by="-input",
        sort_by="-degree",
        min_subset_size=5,
        intersection_plot_elements=0 )
    
    for plot_type, data in kwargs.items():
        for label in data.keys():
            if plot_type in {"point", "bar", "strip", "swarm", "box", "violin", "boxen"}:
                upset.add_catplot(plot_type,label,color="k", elements=7)
            else:
                def colors(x):
                    # Note a try catch statement was added to the upsetplot library at UpSet._plot_bars 
                    # function to allow the library to provide the label names.
                    if iterable(x) and not isinstance(x,str):
                        return [colors(i) for i in x]
                    elif x == "Up":
                        return "r"
                    elif x == "Down":
                        return "b"
                    elif "Mixed" in x:
                        n_ups_and_downs = len( x.split(",") )
                        return [1-1/n_ups_and_downs]*3
                    else:
                        raise "Labels do not conform to desired scheme. (Up, Down or Mixed:{...})"
                upset.add_stacked_bars(label, elements=7, colors=colors, title=label)
    upset.plot(fig)
    return upset
def plot_upset(log2foldchange,padj, logfile=stdout, fig=None):
    filtered_genes = logical_and( log2foldchange.abs() > 1, padj < 0.05 )
    upset_dict = {
                line: [ gene for gene in log2foldchange.index if filtered_genes.loc[gene, line] ]
                for line in log2foldchange.columns
                # for i in range(2)
                # if "-" not in line
            }
    combined_pvalues = {
        gene: combine_pvalues(
                [ padj.loc[gene, line] for line in log2foldchange.columns if gene in upset_dict[line] ],
                "fisher"
            )[1]
        for gene in log2foldchange.index
        if [ line for line, genes in upset_dict.items() if gene in genes ]
    }
    combined_pvalues = {i:-log10(j) if j != 0 else 0  for i,j in combined_pvalues.items() }

    def expression_type_across(gene_id, log2foldchange=log2foldchange, padj=padj, log2foldchange_threshold=1, padj_threshold=0.05, log_file=logfile):
        up = "↑" # Up arrow
        down = "↓" # Down arrow
        met_threshold = logical_and( log2foldchange.loc[gene_id].abs() > log2foldchange_threshold, padj.loc[gene_id] < padj_threshold )
        regulation = {}
        for line, thresh in zip( log2foldchange.columns, met_threshold ):
            regulation[line] = up if log2foldchange.loc[gene_id, line] > log2foldchange_threshold and thresh else (down if log2foldchange.loc[gene_id, line] < -log2foldchange_threshold and thresh else None)
        if all( i == up for i in regulation.values() if i is not None ):
            return "Up"
        elif all( i == down for i in regulation.values() if i is not None ):
            return "Down"
        else:
            ups = [line for line, reg in regulation.items() if reg == up]
            downs = [line for line, reg in regulation.items() if reg == down]
            print(f"{gene_id}: Upregulated in {' and '.join( ', '.join(ups).rsplit(', ',1))} and downregulated in {' and '.join( ', '.join(downs).rsplit(', ',1))}", file=log_file)
            return "Mixed"
    up_or_down = {
        gene: expression_type_across( gene )
        for gene in log2foldchange.index
    }
    if fig is None:
        fig=pyplot.figure(dpi=300 )
    return fig, __plot_upset__(upset_dict,fig=fig, stacked_box={"Intersection Size":up_or_down}, strip={r"-Log$_{10}$(Combined padj)":combined_pvalues} )


def cluster(inp_data, N_TOP, pre_save_location=None, **clustermap_kwargs):
    row_Z, col_Z, mat_top = None, None, None
    if pre_save_location:
        pre_save_location = f"{pre_save_location.strip('.npz')}_{N_TOP}"
        if exists(f"{pre_save_location}.npz"):
            precalc = load(pre_save_location + ".npz", allow_pickle=True)
            row_Z, col_Z = precalc["row_Z"], precalc["col_Z"]
            mat_top = DataFrame( precalc["mat_top_values"], index=precalc["mat_top_index"], columns=precalc["mat_top_columns"] )

    data = inp_data.T if inp_data.shape[0] > inp_data.shape[1] else inp_data
    top_genes = data.var(axis=0).sort_values(ascending=False).head(N_TOP).index
    top_genes = top_genes[::-1]
    
    if mat_top is None:
        mat_top = data.loc[:,top_genes]
    if row_Z is None:
        row_pdist = pdist(mat_top, metric="euclidean")
        row_Z = linkage(row_pdist, method="ward", preserve_input=True)
        row_Z = optimal_leaf_ordering(row_Z, row_pdist)
    if col_Z is None:
        col_pdist = pdist(mat_top.T, metric="euclidean")
        col_Z = linkage(col_pdist, method="ward", preserve_input=True)
        col_Z = optimal_leaf_ordering(col_Z, col_pdist)
        

    if pre_save_location:
        savez(pre_save_location, mat_top_values=mat_top.values, mat_top_index=mat_top.index, 
              mat_top_columns=mat_top.columns, row_Z=row_Z, col_Z=col_Z)
    
    clustermap_kwargs.update(
        dict(
            xticklabels=False,      # too many genes to label
            yticklabels=True,   
            row_linkage=row_Z,      # use our precomputed gene clustering
            col_cluster=True,       # cluster samples too
            col_linkage= col_Z,
        )
    )
    g = clustermap(
        mat_top,
        **clustermap_kwargs
    )
    return g

def plot_coverage(data: dict[str,dict[str, ndarray]], colors: dict[str,str] | dict[str, tuple[int,int,int]], name: str="", left_offset: int=0, right_offset: int=0, ax: Axes=None):
    prev_ax = pyplot.gca()
    if ax is not None:
        pyplot.sca(ax)
    for line in data:
        for index, cond in enumerate(data[line]):
            x = range( -left_offset, data[line][cond].shape[0] - left_offset )
            y = data[line][cond]
            pyplot.plot(x, y, label=f"{line} {cond}", color=colors[line], lw=0.5, linestyle=["-","--"][index % 2])
    ticks = []
    tick_labels = []
    if left_offset:
        ticks.append( -left_offset//2 )
        tick_labels.append(f"{left_offset} bp Upstream")
    ticks.append(0)
    ticks.append( (data[line][cond].shape[0] - left_offset - right_offset)//2 )
    ticks.append( data[line][cond].shape[0] - left_offset - right_offset )
    tick_labels += ["Annotation Start", name if name else "gene", "Annotation End"]
    if right_offset:
        ticks.append( data[line][cond].shape[0] - left_offset - right_offset//2 )
        tick_labels.append(f"{right_offset} bp Downstream")
    pyplot.xticks(ticks, tick_labels, rotation=90)
    pyplot.ylabel("Coverage counts")
    pyplot.legend(labelspacing=0)
    pyplot.sca(prev_ax)