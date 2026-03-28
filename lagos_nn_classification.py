"""
Lagos Aquifer Neural Network Classification and 3D Interpolation
================================================================

Neural network ensemble for automated lithological classification and 3D
spatial interpolation of the Lagos coastal aquifer system from borehole
geophysical logs (gamma ray and electrical resistivity).

The ensemble averages predictions from multiple trained networks to classify
subsurface formations into four hydrostratigraphic classes and generate
virtual boreholes at arbitrary coordinates for 3D geological modelling.

Author: Oluwaseun Franklin Olabode (PhD), University of Aberdeen
Related publication: Olabode et al. (2026, in progress)
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.interpolate import CubicSpline

import tensorflow as tf
from tensorflow import keras

try:
    import srtm
except ImportError:
    print("Warning: srtm package not installed. Run: pip install SRTM.py")
    srtm = None

try:
    import folium
    from folium.plugins import MarkerCluster
except ImportError:
    print("Warning: folium package not installed. Run: pip install folium")
    folium = None

try:
    import plotly.express as px
except ImportError:
    print("Warning: plotly package not installed. Run: pip install plotly")
    px = None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FORMATION_CLASSES = {
    0: "Cemented Clay",
    1: "Freshwater Sand",
    2: "Saline Sand",
    3: "Clay",
}

FORMATION_CMAP = "viridis"
DEPTH_RANGE = (4, 250)
DEPTH_STEP = 1
N_CROSS_SECTION_POINTS = 150


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_ensemble(model_path="nn_models.pkl", scaler_path="scaler.pkl"):
    """Load pre-trained neural network ensemble and feature scaler.

    Parameters
    ----------
    model_path : str
        Path to pickled list of Keras models.
    scaler_path : str
        Path to pickled scikit-learn scaler.

    Returns
    -------
    nn_models : list
        List of trained Keras models.
    scaler : object
        Fitted scikit-learn scaler.
    """
    with open(model_path, "rb") as f:
        nn_models = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    print(f"Loaded ensemble of {len(nn_models)} neural networks.")
    return nn_models, scaler


# ---------------------------------------------------------------------------
# Ensemble prediction
# ---------------------------------------------------------------------------

def apply_nn(nn_models, scaled_input):
    """Average predictions across the neural network ensemble.

    Parameters
    ----------
    nn_models : list
        List of trained Keras models.
    scaled_input : np.ndarray
        Scaled input features (n_samples, n_features).

    Returns
    -------
    avg_output : np.ndarray
        Mean predicted class probabilities (n_samples, n_classes).
    """
    output = nn_models[0].predict(scaled_input, verbose=0)
    for mod in range(1, len(nn_models)):
        output = output + nn_models[mod].predict(scaled_input, verbose=0)
    avg_output = output / len(nn_models)
    return avg_output


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_borehole_data(coordinates_csv="coordinates.csv",
                       nn_data_csv="Neural_Network_Data.csv",
                       conceptual_csv="Conceptual_Testing.csv"):
    """Load borehole coordinates, training data, and conceptual model data.

    Returns
    -------
    df_coords : pd.DataFrame
        Borehole coordinates (latitude, longitude, Borehole).
    df_nn : pd.DataFrame
        Neural network training/testing data.
    df_conceptual : pd.DataFrame
        Conceptual model testing data.
    """
    df_coords = pd.read_csv(coordinates_csv)
    df_nn = pd.read_csv(nn_data_csv)

    df_conceptual = pd.read_csv(conceptual_csv)
    df_conceptual.dropna(subset=["Gamma", "Electrical Resistivity"], inplace=True)
    if "size of diameter" in df_conceptual.columns:
        df_conceptual.drop(["size of diameter"], axis=1, inplace=True)

    return df_coords, df_nn, df_conceptual


# ---------------------------------------------------------------------------
# Single virtual borehole
# ---------------------------------------------------------------------------

def predict_virtual_borehole(lat, lon, nn_models, scaler,
                             elevation_data=None,
                             depth_range=DEPTH_RANGE,
                             depth_step=DEPTH_STEP):
    """Generate a virtual borehole at an arbitrary coordinate.

    Uses SRTM elevation and the neural network ensemble to predict
    formation classes at each depth interval.

    Parameters
    ----------
    lat, lon : float
        Geographic coordinates of the virtual borehole.
    nn_models : list
        Trained neural network ensemble.
    scaler : object
        Fitted feature scaler.
    elevation_data : srtm data object, optional
        Pre-loaded SRTM elevation data.
    depth_range : tuple
        (min_depth, max_depth) in metres.
    depth_step : int
        Depth sampling interval in metres.

    Returns
    -------
    result : pd.DataFrame
        Columns: Depth, class probabilities (0-3), Formation.
    """
    if elevation_data is None and srtm is not None:
        elevation_data = srtm.get_data()

    surface_elev = elevation_data.get_elevation(lat, lon)
    depths = np.arange(depth_range[0], depth_range[1], depth_step)

    pointx = np.full(len(depths), lat)
    pointy = np.full(len(depths), lon)
    pointz = np.array([surface_elev - d for d in depths])

    fg = pd.DataFrame({
        "longitude": pointy,
        "latitude": pointx,
        "z": pointz,
    })

    t_data = scaler.transform(fg)
    probabilities = apply_nn(nn_models, t_data)
    formations = np.argmax(probabilities, axis=1)

    result = pd.DataFrame({
        "Depth": depths,
        "0": probabilities[:, 0],
        "1": probabilities[:, 1],
        "2": probabilities[:, 2],
        "3": probabilities[:, 3],
        "form": -formations,
    })

    return result


# ---------------------------------------------------------------------------
# Cross-section prediction
# ---------------------------------------------------------------------------

def predict_cross_section(lat1, lon1, lat2, lon2,
                          nn_models, scaler,
                          n_points=N_CROSS_SECTION_POINTS,
                          depth_range=DEPTH_RANGE,
                          depth_step=DEPTH_STEP):
    """Predict formations along a 2D cross-section between two coordinates.

    Parameters
    ----------
    lat1, lon1 : float
        Start coordinate.
    lat2, lon2 : float
        End coordinate.
    nn_models : list
        Trained neural network ensemble.
    scaler : object
        Fitted feature scaler.
    n_points : int
        Number of surface points along the cross-section.

    Returns
    -------
    df_section : pd.DataFrame
        Columns: latitude, longitude, Depth, Formation, class probabilities.
    """
    if srtm is None:
        raise ImportError("srtm package required for cross-section prediction.")

    elevation_data = srtm.get_data()
    x_line = np.linspace(lat1, lat2, n_points)
    y_line = np.linspace(lon1, lon2, n_points)
    depths = np.arange(depth_range[0], depth_range[1], depth_step)

    pointx, pointy, pointz = [], [], []
    for i, lat in enumerate(x_line):
        lon = y_line[i]
        elev = elevation_data.get_elevation(lat, lon)
        for d in depths:
            pointx.append(lat)
            pointy.append(lon)
            pointz.append(elev - d)

    fg = pd.DataFrame({
        "longitude": np.array(pointy),
        "latitude": np.array(pointx),
        "z": np.array(pointz),
    })

    t_data = scaler.transform(fg)
    probabilities = apply_nn(nn_models, t_data)
    formations = np.argmax(probabilities, axis=1)

    df_section = pd.DataFrame({
        "latitude": fg["latitude"].values,
        "longitude": fg["longitude"].values,
        "Depth": -fg["z"].values,
        "Formation": -formations,
        "P_class0": probabilities[:, 0],
        "P_class1": probabilities[:, 1],
        "P_class2": probabilities[:, 2],
        "P_class3": probabilities[:, 3],
    })

    return df_section


# ---------------------------------------------------------------------------
# Visualisation: uncertainty log plot
# ---------------------------------------------------------------------------

def plot_uncertainty_log(log_df, save_path=None):
    """Plot class probabilities and predicted formation for a single borehole.

    Parameters
    ----------
    log_df : pd.DataFrame
        Must contain columns: Depth, 0, 1, 2, 3, form.
    save_path : str, optional
        If provided, save figure to this path.
    """
    logs = log_df.sort_values(by="Depth")
    ztop = logs["Depth"].min()
    zbot = logs["Depth"].max()

    cluster = np.zeros((len(logs), 100))
    for i in range(100):
        cluster[:, i] = logs["form"].values

    fig, ax = plt.subplots(nrows=1, ncols=5, figsize=(14, 12))

    class_labels = ["Class 0\n(Cemented Clay)", "Class 1\n(Freshwater Sand)",
                    "Class 2\n(Saline Sand)", "Class 3\n(Clay)"]
    line_colors = ["g", "b", "r", "orange"]

    for i in range(4):
        ax[i].plot(logs[str(i)], logs["Depth"], f"-{line_colors[i][0]}")
        ax[i].set_xlabel(class_labels[i])
        ax[i].set_xlim(logs[str(i)].min(), logs[str(i)].max())

    im = ax[4].imshow(cluster, interpolation="none", aspect="auto",
                      cmap=FORMATION_CMAP, vmin=-3, vmax=0)
    ax[4].set_xlabel("Formation")

    for i in range(len(ax)):
        ax[i].set_ylim(ztop, zbot)
        ax[i].invert_yaxis()
        ax[i].grid(True, alpha=0.3)
        ax[i].locator_params(axis="x", nbins=3)

    ax[0].set_ylabel("Depth (m)")
    for i in range(1, len(ax)):
        ax[i].set_yticklabels([])

    plt.suptitle("Neural Network Ensemble — Class Probabilities & Formation",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Visualisation: real borehole with spline interpolation
# ---------------------------------------------------------------------------

def plot_real_borehole(logs_df, real_logs_df, save_path=None):
    """Plot gamma, resistivity, and formation for a real borehole.

    Parameters
    ----------
    logs_df : pd.DataFrame
        Predicted formation log with Depth (m), Formation columns.
    real_logs_df : pd.DataFrame
        Raw borehole logs with Depth (m), Gamma, Electrical Resistivity.
    save_path : str, optional
        If provided, save figure to this path.
    """
    logs = logs_df.sort_values(by="Depth (m)")
    ztop = logs["Depth (m)"].min()
    zbot = logs["Depth (m)"].max()

    # Spline interpolation of raw geophysical logs
    spline_g = CubicSpline(
        real_logs_df["Depth (m)"].values,
        real_logs_df["Gamma"].values,
    )
    spline_r = CubicSpline(
        real_logs_df["Depth (m)"].values,
        real_logs_df["Electrical Resistivity"].values,
    )

    logs = logs.copy()
    logs["Gamma"] = spline_g(logs["Depth (m)"].values)
    logs["Electrical Resistivity"] = spline_r(logs["Depth (m)"].values)
    logs["Electrical Resistivity"] = np.log10(
        logs["Electrical Resistivity"] + 0.01
    )

    # Formation image strip
    cluster = np.zeros((len(logs), 100))
    for i in range(100):
        cluster[:, i] = logs["Formation"].values

    fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(8, 12))

    ax[0].plot(logs["Gamma"], logs["Depth (m)"], "-g")
    ax[0].set_xlabel("GR")
    ax[0].set_xlim(logs["Gamma"].min(), logs["Gamma"].max())

    ax[1].plot(logs["Electrical Resistivity"], logs["Depth (m)"], "-b")
    ax[1].set_xlabel("Resistivity (log10)")
    ax[1].set_xlim(
        logs["Electrical Resistivity"].min(),
        logs["Electrical Resistivity"].max(),
    )

    im = ax[2].imshow(cluster, interpolation="none", aspect="auto",
                      cmap=FORMATION_CMAP, vmin=-3, vmax=0)
    ax[2].set_xlabel("Formation")

    for i in range(len(ax)):
        ax[i].set_ylim(ztop, zbot)
        ax[i].invert_yaxis()
        ax[i].grid(True, alpha=0.3)
        ax[i].locator_params(axis="x", nbins=3)

    ax[0].set_ylabel("Depth (m)")
    ax[1].set_yticklabels([])
    ax[2].set_yticklabels([])

    plt.suptitle("Borehole Geophysical Logs & Predicted Formation",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Visualisation: interactive borehole map
# ---------------------------------------------------------------------------

def create_borehole_map(df_coords, highlight_borehole=None):
    """Create an interactive Folium map of borehole locations.

    Parameters
    ----------
    df_coords : pd.DataFrame
        Must contain latitude, longitude, Borehole columns.
    highlight_borehole : str, optional
        Name of a borehole to highlight with a marker.

    Returns
    -------
    m : folium.Map
    """
    if folium is None:
        raise ImportError("folium package required for mapping.")

    coords = df_coords[["latitude", "longitude"]].values
    centre = np.mean(coords, axis=0)

    m = folium.Map(
        location=[centre[0], centre[1]],
        zoom_start=12,
        tiles="OpenStreetMap",
    )

    dat = df_coords[["latitude", "longitude", "Borehole"]].values
    for lat, lon, name in dat:
        folium.CircleMarker(
            [lat, lon],
            popup=name,
            radius=4,
            tooltip=name,
            fill=True,
            color="blue",
            fill_opacity=0.7,
        ).add_to(m)

    if highlight_borehole is not None:
        for lat, lon, name in dat:
            if name == highlight_borehole:
                folium.Marker(
                    [lat, lon],
                    popup=name,
                    tooltip=name,
                ).add_to(m)

    return m


# ---------------------------------------------------------------------------
# Visualisation: 3D stratigraphy
# ---------------------------------------------------------------------------

def plot_3d_stratigraphy(df_section, title="Lagos Aquifer 3D Stratigraphy"):
    """Interactive 3D scatter plot of predicted formations.

    Parameters
    ----------
    df_section : pd.DataFrame
        Must contain latitude, longitude, Depth, Formation columns.
    title : str
        Plot title.

    Returns
    -------
    fig : plotly Figure
    """
    if px is None:
        raise ImportError("plotly package required for 3D visualisation.")

    fig = px.scatter_3d(
        df_section,
        x="longitude",
        y="latitude",
        z="Depth",
        color="Formation",
        color_continuous_scale="viridis",
        title=title,
        symbol_sequence=["square"],
    )

    fig.update_layout(scene=dict(
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        zaxis_title="Depth (m, negative down)",
        zaxis=dict(autorange="reversed"),
    ))

    return fig


# ---------------------------------------------------------------------------
# Cross-section map overlay
# ---------------------------------------------------------------------------

def add_cross_section_to_map(m, lat1, lon1, lat2, lon2):
    """Add a cross-section line to an existing Folium map.

    Parameters
    ----------
    m : folium.Map
        Existing map object.
    lat1, lon1, lat2, lon2 : float
        Start and end coordinates.

    Returns
    -------
    m : folium.Map
    """
    if folium is None:
        raise ImportError("folium package required.")

    coordinates = [[lat1, lon1], [lat2, lon2]]
    folium.PolyLine(
        locations=coordinates,
        weight=5,
        color="red",
        tooltip="Cross-section line",
    ).add_to(m)

    return m


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    """Run the full classification and visualisation pipeline."""

    print("=" * 65)
    print("Lagos Aquifer — Neural Network Ensemble Classification")
    print("=" * 65)

    # --- Load models and data ---
    nn_models, scaler = load_ensemble("nn_models.pkl", "scaler.pkl")
    df_coords, df_nn, df_conceptual = load_borehole_data()
    borehole_names = df_nn["Boreholes ID"].unique()
    print(f"Boreholes in dataset: {len(borehole_names)}")

    # --- Virtual borehole prediction ---
    print("\n--- Generating virtual borehole ---")
    vb = predict_virtual_borehole(
        lat=6.4970, lon=3.3879,
        nn_models=nn_models, scaler=scaler,
    )
    os.makedirs("outputs", exist_ok=True)
    plot_uncertainty_log(vb, save_path="outputs/virtual_borehole_log.png")

    # --- Borehole map ---
    print("\n--- Creating borehole map ---")
    m = create_borehole_map(df_coords, highlight_borehole="KBH16")

    # --- Cross-section ---
    print("\n--- Predicting cross-section ---")
    la1, lo1 = 6.5023, 3.3768
    la2, lo2 = 6.5003, 3.3925
    m = add_cross_section_to_map(m, la1, lo1, la2, lo2)
    m.save("outputs/borehole_map.html")
    print("Saved: outputs/borehole_map.html")

    df_section = predict_cross_section(
        la1, lo1, la2, lo2,
        nn_models=nn_models, scaler=scaler,
    )

    # --- 3D visualisation ---
    print("\n--- Generating 3D stratigraphy ---")
    fig = plot_3d_stratigraphy(df_section)
    fig.write_html("outputs/3d_stratigraphy.html")
    print("Saved: outputs/3d_stratigraphy.html")

    print("\n✓ Pipeline complete. See outputs/ directory.")


if __name__ == "__main__":
    main()
