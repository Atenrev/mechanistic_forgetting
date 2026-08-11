import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import networkx as nx
import math
import itertools

from typing import Optional, Union, List
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from ..models.old_toy_models import *


def plot_feats(model: Union[EncoderDecoderModel, ToyMLPModel], T: int, feat_names: Optional[str] = None, save_path: Optional[str] = None, show: bool = True):
    # plots columns of W
    W = model.W.detach().cpu()
    # W is 2 x n

    fig = plt.figure(figsize=(8, 8))
    max_abs = abs(max(W.min(), W.max(), key=abs)).item()
    max_abs = math.ceil(max_abs*10) / 10 + 0.1
    plt.xlim(-max_abs, max_abs)
    plt.ylim(-max_abs, max_abs)
    plt.xticks(np.linspace(-max_abs, max_abs, num=10))
    plt.yticks(np.linspace(-max_abs, max_abs, num=10))

    plt.plot(W[0], W[1], 'o', color='blue')

    # connect every point to (0, 0)
    plt.plot([0, 0], [0, 0], '', color='blue')

    if feat_names is None:
        feat_names = [f'f{i}' for i in range(W.shape[1])]

    for i, (x, y) in enumerate(zip(W[0], W[1])):
        plt.plot([0, x], [0, y], color='blue')
        plt.text(x, y+.05, feat_names[i], fontsize=12, ha='center')

    if save_path is not None:
        plt.savefig(save_path)

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_3d_feats(model, feat_names: Optional[List[str]] = None, show: bool = True):
    """
    Plots 3D points from a given 3xn matrix.

    Parameters:
        matrix (numpy.ndarray): A 3xn matrix where each column represents a point in 3D space.
    """
    # %matplotlib widget
    W = model.W.detach().cpu().numpy()

    if feat_names is None:
        feat_names = [f'f{i}' for i in range(W.shape[1])]

    if W.shape[0] != 3:
        raise ValueError(
            "Input matrix must have 3 rows representing x, y, and z coordinates.")

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    # ax = Axes3D(fig)

    ax.scatter(W[0, :], W[1, :], W[2, :], c='b', marker='o')

    # Add labels to each point
    for i in range(W.shape[1]):
        ax.text(W[0, i], W[1, i], W[2, i], feat_names[i], color='black')

    # Connect every point to every other point
    for i, j in itertools.combinations(range(W.shape[1]), 2):
        ax.plot([W[0, i], W[0, j]],
                [W[1, i], W[1, j]],
                [W[2, i], W[2, j]], c='r', alpha=0.3)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('3D Scatter Plot with Fully Connected Points')

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_sample_h(data, classes, model: Union[EncoderDecoderModel, ToyMLPModel], T: int, class_names: Optional[str] = None, save_path: Optional[str] = None, show: bool = True):
    hs_x = []
    hs_y = []

    with torch.no_grad():
        h = model(data).hidden

    hs_x = h[0].cpu().numpy()
    hs_y = h[1].cpu().numpy()

    # Generate a color map, using unique classes
    unique_classes = np.unique(classes)
    colors = plt.cm.get_cmap('tab10', len(unique_classes))

    fig = plt.figure(figsize=(8, 8))
    max_abs = abs(max(h.min(), h.max(), key=abs)).item()
    max_abs = math.ceil(max_abs*10) / 10 + 0.1
    plt.xlim(-max_abs, max_abs)
    plt.ylim(-max_abs, max_abs)
    plt.xticks(np.linspace(-max_abs, max_abs, num=10))
    plt.yticks(np.linspace(-max_abs, max_abs, num=10))

    # Plot each point with a color depending on its class
    for i, (x, y) in enumerate(zip(hs_x, hs_y)):
        class_idx = classes[i]  # Get the class of the current point
        plt.plot(x, y, 'o', color=colors(class_idx))

        # # Connect every point to (0, 0)
        # plt.plot([0, x], [0, y], color=colors(class_idx))

    # Create custom legend with one entry per class
    legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor=colors(i), markersize=10, label=class_names[i] if class_names else f"Class {i}")
                       for i in unique_classes]

    # Add the legend
    plt.legend(handles=legend_elements,
               loc='upper right', bbox_to_anchor=(1.2, 1))

    if save_path is None:
        save_path = f'hidden_{T}.png'

    plt.savefig(save_path, bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_pca_tsne(tensor: torch.Tensor, show: bool = True):
    n, f = tensor.shape
    if f < 2:
        raise ValueError("Feature dimension must be at least 2")

    data = tensor.cpu().numpy()

    # PCA
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(data)

    # t-SNE
    tsne = TSNE(n_components=2, perplexity=min(30, n - 1), random_state=42)
    tsne_result = tsne.fit_transform(data)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # PCA Plot
    axes[0].scatter(pca_result[:, 0], pca_result[:, 1], alpha=0.6)
    axes[0].set_title("PCA Plot")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")

    # t-SNE Plot
    axes[1].scatter(tsne_result[:, 0], tsne_result[:, 1], alpha=0.6)
    axes[1].set_title("t-SNE Plot")
    axes[1].set_xlabel("t-SNE1")
    axes[1].set_ylabel("t-SNE2")

    if show:
        plt.show()
    else:
        plt.close(fig)
            
            
def plot_bars(data, x_label, y_label, title, save_path, y_lim=(0, 1), color='skyblue', size=(12, 8)):
    """
    Plots a bar chart of the input data and saves it to the specified path.
    
    Parameters:
    - data: List or iterable of values (expected between y_lim[0] and y_lim[1])
    - x_label: Label for the X-axis
    - y_label: Label for the Y-axis
    - title: Title of the plot
    - save_path: File path to save the plot (e.g., 'plot.png')
    - y_lim: Tuple indicating Y-axis limits (default: (0, 1))
    - color: Color of the bars (default: 'skyblue')
    - size: Tuple indicating the figure size (default: (12, 8))
    """
    labels = [f"F{i}" for i in range(len(data))]

    plt.figure(figsize=size)
    plt.bar(labels, data, color=color)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.ylim(y_lim)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_bar_with_error(values, errors, labels, x_label, y_label, title=None, save_path=None, size=(7, 4)):
    """
    Creates a bar plot with error bars.
    
    Parameters:
    - values: Array of bar heights
    - errors: Array of error values (same length as values)
    - labels: Labels for each bar (same length as values)
    - x_label: Label for the X-axis
    - y_label: Label for the Y-axis
    - title: Optional title for the plot
    - save_path: Path to save the figure
    - size: Tuple indicating the figure size (default: (7, 4))
    """
    plt.figure(figsize=size)
    x = np.arange(len(labels))
    bars = plt.bar(x, values, yerr=errors, align='center', 
                  capsize=5, error_kw={'elinewidth': 1.5})
    
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.tight_layout()
    
    if title:
        plt.title(title)
    
    if save_path:
        plt.savefig(save_path)
    
    plt.close()


def plot_metric_over_time(data, title, label=None, save_path=None, show: bool = True, y_lim=None):
    """
    Plots the reconstruction loss values over time for given key.

    Parameters:
    - data: A list of lists containing the values to plot. Format:
        [[value1_task1, value1_task2, ...], [value2_task1, value2_task2, ...], ...]

    Example:
    plot_metric(data)
    """
    # X-axis: index positions
    x = list(range(0, len(data[0])))

    if label is None:
        label = "Value"

    # Create a figure and a set of subplots
    fig = plt.figure()

    # Plot each series
    for idx, series in enumerate(data):
        if type(label) is list:
            plt.plot(x, series, marker='o', label=f'{label[idx]}')
        else:
            plt.plot(x, series, marker='o', label=f'{label} {idx+1}')

    if y_lim is not None:
        plt.ylim(y_lim[0], y_lim[1])
    
    # Labels and title
    plt.xlabel("Task")
    plt.ylabel(title)
    plt.xticks(x)
    plt.title(f"{title} Over Time")
    plt.legend()
    plt.grid(True)

    if save_path is not None:
        plt.savefig(save_path)

    # Show plot
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_line_std_graph(x, y, std, x_label, y_label, title, save_path, colors=None, log_x=False, x_ticks=None, x_labels=None, y_labels=None, y_lim=None, size=(12, 8), annotate_last=False):
    # Set up the figure and axis
    fig, ax = plt.subplots()
    # Make figure larger
    fig.set_size_inches(size[0], size[1])

    # Plotting multiple line graphs
    if colors is None:
        if isinstance(y[0], list) or isinstance(y[0], np.ndarray):
            # Different colors for each sublist
            colors = ['skyblue', 'orange', 'green', 'red', 'purple', 'brown',
                      'pink', 'gray', 'olive', 'cyan', 'black', 'yellow', 'magenta']
        else:
            colors = 'skyblue'

    if not isinstance(y[0], list) and not isinstance(y[0], np.ndarray):
        y = [y]
        std = [std]
        colors = [colors]

    x = np.array(x)
    if len(x.shape) == 1:
        x = [x] * len(y)

    for i, y_vals in enumerate(y):
        color = colors[i]
        if y_labels is not None and not annotate_last:
            label = y_labels[i]
        else:
            label = None

        ax.plot(x[i], y_vals, linestyle='-', color=color, label=label)
        ax.fill_between(x[i], y_vals - std[i], y_vals +
                        std[i], color=color, alpha=0.2)

    if annotate_last and y_labels is not None:
        y_arr = np.array(y)[:, -1]
        # Order the labels by the last value
        y_labels = [y_labels[i] for i in np.argsort(y_arr)]
        colors = [colors[i] for i in np.argsort(y_arr)]
        offset = 0.1 * y_lim[1]

        # Annotate the labels in order
        for i in range(len(y_labels)):
            y_val = offset * i + offset
            ax.annotate(y_labels[i], xy=(x[i][-1], y_val), xytext=(x[i]
                        [-1]+0.25, y_val), va='center', color=colors[i], weight='bold')

    # Setting the x-axis scale
    if log_x:
        ax.set_xscale('log')
        ax.set_xticks(x[0])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())

    # Setting the x-axis tick positions and labels
    if x_ticks is not None:
        if x_labels is None:
            ax.set_xticks(np.arange(0, len(x_ticks)))
            ax.set_xticklabels(x_ticks)
        else:
            ax.set_xticks(x_ticks)
            ax.set_xticklabels(x_labels)

    # Setting the y-axis scale
    if y_lim is not None:
        ax.set_ylim(y_lim[0], y_lim[1])

    # Adding labels, legend, and title
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    if y_labels is not None and not annotate_last:
        ax.legend()

    # Adjusting the appearance
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Save the graph to disk
    # plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_histogram(data, bins, x_label, y_label, title, save_path, color='skyblue', size=(12, 8)):
    # Set up the figure and axis
    fig, ax = plt.subplots()
    fig.set_size_inches(size[0], size[1])

    # Plotting the histogram
    ax.hist(data, bins=bins, color=color)

    # Adding labels and title
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)

    # Adjusting the appearance
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Save the graph to disk
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_feature_connections(model_weights, names=None, threshold=0.1, save_path=None, show: bool = True, figsize=(8, 6)):
    """
    Plots a network graph where each node is a feature (column of the weight matrix).
    The edges are the absolute dot product between each pair of features.

    Parameters:
    - weights: the weight matrix of the model.
    - names: List mapping node indices to their names.
    """
    if type(model_weights) is torch.Tensor or type(model_weights) is torch.nn.Parameter:
        model_weights = model_weights.detach().cpu().numpy()
        
    dot_products = np.dot(model_weights.T, model_weights)

    G = nx.Graph()

    # Add all nodes first to ensure isolated nodes are included
    all_nodes = set(range(model_weights.shape[1]))
    G.add_nodes_from(all_nodes)  # Ensure every node is added

    edge_colors = []

    # Add edges
    for i in range(len(all_nodes)):
        for j in range(i + 1, len(all_nodes)):
            value = dot_products[i, j]
            value_abs = abs(value)
            if value_abs > threshold:
                G.add_edge(i, j, weight=value_abs)
                edge_colors.append("red" if value > 0 else "blue")
                
    # Get edge weights for transparency
    weights = [G[u][v]['weight'] for u, v in G.edges()]
    max_weight = max(weights) if weights else 1  # Avoid division by zero
    max_weight = max(max_weight, 1)

    # Normalize weights for alpha (transparency)
    edge_alphas = [w / max_weight for w in weights]

    # Find connected components (subgraphs)
    subgraphs = list(nx.connected_components(G))

    # Define colors based on subgraph sizes
    color_map = {1: "pink", 2: "yellow", 3: "green",
                 4: "blue", 5: "orange", 6: "red", 
                 7: "purple", 8: "brown", 9: "gray"}

    # Assign colors to nodes and edges
    node_colors = {}

    for subgraph in subgraphs:
        subgraph_size = len(subgraph)
        # Default to gray if size not in map
        color = color_map.get(subgraph_size, "gray")

        for node in subgraph:
            node_colors[node] = color  # Assign node color

    # Generate positions for nodes
    pos = nx.spring_layout(G, weight='weight', k=None, scale=1)

    # Draw the graph
    plt.figure(figsize=figsize)
    
    # Draw edges with transparency
    nx.draw_networkx_edges(G, pos, edgelist=G.edges, edge_color=edge_colors, alpha=edge_alphas, width=2)
    # for (edge, alpha) in zip(G.edges(), edge_alphas):
    #     nx.draw_networkx_edges(G, pos, edgelist=[edge], width=2, alpha=alpha)
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_color=[node_colors[n] for n in G.nodes()], node_size=1000)

    # Create a dictionary to map indices to names
    if names is not None:
        labels = {i: names[i] for i in range(len(names))}
        nx.draw_networkx_labels(G, pos, labels, font_size=12, font_color="black")

    if save_path is not None:
        plt.savefig(save_path)

    if show:
        plt.show()
    else:
        plt.close()


def plot_nodes(connections, names, save_path=None, show: bool = True):
    """
    Plots a network graph where each node is labeled with its corresponding name.
    The nodes and edges are colored based on the number of nodes in each subgraph.

    Parameters:
    - connections: List of lists, where each inner list represents a connected subgraph.
    - names: List mapping node indices to their names.
    """
    G = nx.Graph()

    # Add all nodes first to ensure isolated nodes are included
    # Flatten list
    all_nodes = set(node for subgraph in connections for node in subgraph)
    G.add_nodes_from(all_nodes)  # Ensure every node is added

    # Add edges
    for subgraph in connections:
        for i in range(len(subgraph)):
            for j in range(i + 1, len(subgraph)):  # Connect all nodes within the subgraph
                G.add_edge(subgraph[i], subgraph[j])

    # Find connected components (subgraphs)
    subgraphs = list(nx.connected_components(G))

    # Define colors based on subgraph sizes
    color_map = {1: "pink", 2: "yellow", 3: "green",
                 4: "blue", 5: "red", 6: "purple"}

    # Assign colors to nodes and edges
    node_colors = {}
    edge_colors = []

    for subgraph in subgraphs:
        subgraph_size = len(subgraph)
        # Default to gray if size not in map
        color = color_map.get(subgraph_size, "gray")

        for node in subgraph:
            node_colors[node] = color  # Assign node color

        for edge in G.edges():
            if edge[0] in subgraph and edge[1] in subgraph:
                edge_colors.append(color)

    # Generate positions for nodes
    # ⬅️ Adjust `k` and `scale` here!
    pos = nx.spring_layout(G, k=1.5, scale=1)

    # Draw the graph
    plt.figure(figsize=(8, 6))
    nx.draw(G, pos,
            with_labels=False,
            node_color=[node_colors[n] for n in G.nodes()],
            edge_color=edge_colors, node_size=1000,
            width=2, ax=plt.gca())

    # Create a dictionary to map indices to names
    labels = {i: names[i] for i in range(len(names))}
    nx.draw_networkx_labels(G, pos, labels, font_size=12, font_color="black")

    # Show the graph
    plt.title("Feature Geometry Graph")

    if save_path is not None:
        plt.savefig(save_path)

    if show:
        plt.show()
    else:
        plt.close()
        
        
def plot_column_angle_histogram(angles, feature_names, show: bool = True, save_path=None):
    num_columns = len(feature_names)
    
    angle_matrix = np.zeros((num_columns, num_columns))
    
    idx = 0
    for i in range(num_columns):
        for j in range(i + 1, num_columns):
            angle_matrix[i, j] = angles[idx]
            angle_matrix[j, i] = angles[idx]
            idx += 1
    
    fig, ax = plt.subplots()
    x = np.arange(num_columns)
    width = 0.2
    
    for i in range(num_columns):
        other_angles = np.delete(angle_matrix[i], i)  # Remove diagonal (self-comparison)
        bar_positions = x[i] + np.linspace(-width, width, len(other_angles))
        bars = ax.bar(bar_positions, other_angles, width)
        
        for bar, j in zip(bars, np.delete(np.arange(num_columns), i)):
            ax.text(bar.get_x() + bar.get_width()/2, max(27, bar.get_height() - 2), 
                    feature_names[j], ha='center', va='top', 
                    color="black", rotation=90)
    
    ax.set_xticks(x)
    ax.set_xticklabels([feature_names[i] for i in range(num_columns)])
    ax.set_ylabel('Angle (degrees)')
    ax.set_title('Feature angles')
    
    if save_path is not None:
        plt.savefig(save_path)
        
    if show:
        plt.show()
    else:
        plt.close(fig)
        
        
def plot_trajectories(matrices, feat_names=None, show: bool = True, save_path=None):
    num_steps = len(matrices)  # Number of time steps
    num_points = matrices[0].shape[1]  # Number of pointsç
    # min_x = min_y = np.min([np.min(mat) for mat in matrices]) - 0.2
    # max_x = max_y = np.max([np.max(mat) for mat in matrices]) + 0.2
    min_x = min_y = -1.8
    max_x = max_y = 1.8
     
    # Create a figure
    plt.figure(figsize=(8, 6))
    
    for i in range(num_points):
        trajectory = np.array([mat[:, i] for mat in matrices])  # Extract trajectory for point i
        x, y = trajectory[:, 0], trajectory[:, 1]
        
        points = np.array([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        
        # Generate a unique colormap for each point
        cmap = cm.get_cmap('jet')
        norm = plt.Normalize(0, num_steps)
        array = np.linspace(0, 1, num_steps)
        lc = LineCollection(segments, array=array, cmap=cmap, linewidth=2)
        plt.gca().add_collection(lc)
        
        # Plot the vector connecting 0 to the final point
        plt.plot([0, x[-1]], [0, y[-1]], '-', color='black', alpha=0.5, linewidth=1)
        
        if feat_names is not None:
            plt.text(x[-1], y[-1]+0.1, feat_names[i], fontsize=10, alpha=0.5, ha='center')

    plt.colorbar(lc, label='Time step')            
    plt.legend
    plt.xlim(min_x, max_x)
    plt.ylim(min_y, max_y)
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.title("Optimization trajectories")
    plt.grid(True)
    
    if save_path is not None:
        plt.savefig(save_path)
        
    if show:
        plt.show()
    else:
        plt.close()
        
        
def plot_neuron_feature_stack(W, feature_names=None, colors=None, figsize=(9, 2), left_title=None, save_path=None, show: bool = True):
    """
    Creates a stacked bar chart showing how each neuron combines features.
    
    Parameters:
    - W: np.ndarray of shape (m, n) where m = neurons, n = features
    - feature_names: List of names for each feature (column in W)
    - colors: List of colors for each feature
    - figsize: Size of the figure as (width, height)
    - left_title: Optional title to display on the left side
    - save_path: Path to save the figure
    - show: Whether to display the figure
    """
    m, n = W.shape
    indices = np.arange(m)

    if feature_names is None:
        feature_names = [f"F{j}" for j in range(n)]
    if colors is None:
        cmap = plt.get_cmap("tab10")
        colors = [cmap(j % 10) for j in range(n)]

    fig, ax = plt.subplots(figsize=figsize)

    cum_pos = np.zeros(m)
    cum_neg = np.zeros(m)

    for j in range(n):
        values = W[:, j]
        pos = np.where(values >= 0, values, 0)
        neg = np.where(values < 0, values, 0)

        ax.bar(indices, pos, bottom=cum_pos, color=colors[j], width=0.8,
               edgecolor='black', linewidth=0, label=feature_names[j])
        ax.bar(indices, neg, bottom=cum_neg, color=colors[j], width=0.8,
               edgecolor='black', linewidth=0)

        cum_pos += pos
        cum_neg += neg

    ax.axhline(0, color='black', linewidth=2)
    ax.set_xticks([])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlim(-0.5, m - 0.5)
    # ax.set_ylim(-1.1, 1.1)
    for spine in ['top', 'right', 'left', 'bottom']:
        ax.spines[spine].set_visible(False)

    # Move legend far right
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False)

    if left_title:
        ax.annotate(left_title, xy=(-0.1, 0.5), xycoords='axes fraction',
                    ha='right', va='center', fontsize=12, annotation_clip=False)

    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path)
        
    if show:
        plt.show()
    else:
        plt.close(fig)


__all__ = [
    'plot_feats',
    'plot_3d_feats',
    'plot_sample_h',
    'plot_pca_tsne',
    'create_multiple_heatmaps',
    'feature_heatmap',
    'plot_bars',
    'plot_bar_with_error',
    'plot_metric_over_time',
    'plot_line_std_graph',
    'plot_histogram',
    'plot_feature_connections',
    'plot_nodes',
    'plot_column_angle_histogram',
    'plot_trajectories',
    'plot_neuron_feature_stack',
]
