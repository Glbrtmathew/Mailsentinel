"""Halaman 03: Kampanye Serangan & Peta Jaringan Ancaman."""

from __future__ import annotations

import sys
from pathlib import Path

_DASH_DIR = Path(__file__).resolve().parent.parent
if str(_DASH_DIR) not in sys.path:
    sys.path.insert(0, str(_DASH_DIR))
import _bootstrap  # noqa: F401

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from dashboard.utils import (
    PALETTE,
    apply_cybersecurity_theme,
    configure_page,
    load_campaign_assignments,
    load_campaigns_data,
    load_graph_data,
    render_page_header,
    render_section_intro,
    render_stat_strip,
    style_figure,
)

configure_page("03 Kampanye & Jaringan | MailSentinel", ":material/hub:")
apply_cybersecurity_theme()

campaigns = load_campaigns_data()
assignments = load_campaign_assignments()
graph_data = load_graph_data()

nodes = graph_data.get("nodes", [])
edges = graph_data.get("edges", [])
analytics = graph_data.get("analytics", {})

NODE_TYPE_ID = {
    "campaign": "Kelompok Kampanye",
    "domain": "Domain Situs/Email",
    "url": "Tautan (URL)",
    "sender": "Pengirim",
    "email": "Email Penipuan",
}

render_page_header(
    kicker="INTELIJEN & POLA • KAMPANYE SERANGAN",
    title="Pengelompokan Kampanye Penipuan & Peta Jaringan",
    subtitle=(
        "Mengelompokkan email penipuan yang memakai pola kalimat mirip menjadi kelompok kampanye, "
        "serta memetakan hubungan antara pengirim, domain, tautan, dan kampanye."
    ),
    status_text=f"{len(campaigns)} KAMPANYE TERPETA",
    status_kind="warn" if campaigns else "info",
)

camp_df = pd.DataFrame(campaigns) if campaigns else pd.DataFrame()
total_clustered = int(camp_df["size"].sum()) if (not camp_df.empty and "size" in camp_df) else 0
largest_camp = int(camp_df["size"].max()) if (not camp_df.empty and "size" in camp_df) else 0

render_stat_strip(
    [
        {"label": "Kelompok Kampanye Aktif", "value": f"{len(camp_df)}", "note": "Terbentuk otomatis dari pola teks serupa", "accent": PALETTE["accent"]},
        {"label": "Email dalam Kampanye", "value": f"{total_clustered:,}", "note": "Sampel penipuan yang dikelompokkan", "accent": PALETTE["danger"]},
        {"label": "Kampanye Paling Masif", "value": f"{largest_camp:,}", "note": "Jumlah email terbanyak dalam satu pola", "accent": PALETTE["warn"]},
        {
            "label": "Komunitas Jaringan",
            "value": f"{analytics.get('num_communities', 0)}",
            "note": f"{analytics.get('num_nodes', len(nodes))} titik & {analytics.get('num_edges', len(edges))} relasi",
            "accent": PALETTE["teal"],
        },
    ]
)

if not camp_df.empty:
    render_section_intro(
        "Kelompok Kampanye Penipuan Terbesar & Proporsinya",
        "Setiap batang mewakili satu pola serangan massal (misalnya penipuan produk palsu, perangkat lunak bajakan, atau link login). Treemap di kanan memperlihatkan porsi ukurannya.",
    )
    c1, c2 = st.columns([1.15, 1.0], gap="large")
    with c1:
        camp_plot = camp_df.sort_values("size", ascending=True).copy()
        camp_plot["nama_ringkas"] = camp_plot["campaign_name"].astype(str).str.slice(0, 34)
        camp_plot["kata_kunci"] = camp_plot["top_terms"].apply(lambda x: ", ".join(x[:4]) if isinstance(x, list) else str(x))
        fig_bar = px.bar(
            camp_plot,
            x="size",
            y="nama_ringkas",
            orientation="h",
            text="size",
            hover_data=["campaign_name", "kata_kunci"],
            color_discrete_sequence=[PALETTE["danger"]],
            title="Jumlah Email pada Setiap Kampanye Serangan",
        )
        fig_bar.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_bar.update_layout(yaxis_title="", xaxis_title="Jumlah Email", xaxis_range=[0, camp_plot["size"].max() * 1.18])
        st.plotly_chart(style_figure(fig_bar, height=410, show_legend=False), width="stretch")

    with c2:
        camp_tree = camp_df.copy()
        camp_tree["kata_kunci"] = camp_tree["top_terms"].apply(lambda x: ", ".join(x[:3]) if isinstance(x, list) else "")
        fig_tree = px.treemap(
            camp_tree,
            path=["campaign_name"],
            values="size",
            color="size",
            hover_data=["kata_kunci"],
            color_continuous_scale=["#161C26", "#D29922", "#F85149"],
            title="Porsi Ukuran Antar Kampanye Serangan",
        )
        fig_tree.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_figure(fig_tree, height=410, show_legend=False), width="stretch")

    if not assignments.empty and "similarity" in assignments.columns:
        render_section_intro(
            "Tingkat Kemiripan Isi Email & Detail Kampanye",
            "Semakin tinggi nilai kemiripan (mendekati 1), semakin seragam isi email di dalam kelompok tersebut. Pilih salah satu kampanye di kanan untuk melihat kata kunci dan domainnya.",
        )
        c3, c4 = st.columns([1.2, 0.9], gap="large")
        with c3:
            assign_plot = assignments[assignments["cluster_id"] != -1].copy()
            assign_plot["Kampanye"] = assign_plot["cluster_id"].apply(lambda cid: f"K-{int(cid) + 1:02d}")
            fig_box = px.box(
                assign_plot.sample(min(8000, len(assign_plot)), random_state=42),
                x="Kampanye",
                y="similarity",
                color_discrete_sequence=[PALETTE["accent"]],
                title="Sebaran Kemiripan Email dalam Tiap Kampanye",
            )
            fig_box.update_layout(yaxis_title="Skor Kemiripan (0 - 1)", xaxis_title="Kode Kampanye")
            st.plotly_chart(style_figure(fig_box, height=350, show_legend=False), width="stretch")

        with c4:
            selected_name = st.selectbox("Pilih Kampanye untuk Dilihat Detailnya", camp_df["campaign_name"].tolist())
            sel_row = camp_df[camp_df["campaign_name"] == selected_name].iloc[0]
            st.markdown(f"**Metode Pengelompokan:** `{sel_row.get('cluster_method', 'kmeans').upper()}` &nbsp;|&nbsp; **Volume:** `{sel_row.get('size', 0):,}` email")
            st.markdown("**Kata Kunci yang Paling Sering Muncul:**")
            terms = sel_row.get("top_terms", [])
            if isinstance(terms, list) and terms:
                st.write(" • ".join(f"`{t}`" for t in terms))
            st.markdown("**Domain yang Sering Terlibat:**")
            doms = sel_row.get("top_domains", [])
            if isinstance(doms, list) and doms:
                for d in doms:
                    st.code(d, language=None)
            else:
                st.caption("Tidak ada domain yang terasosiasi pada sampel ini.")

    with st.expander("Lihat Tabel Lengkap Semua Kampanye"):
        table_df = camp_df.copy()
        for col in ("top_terms", "top_domains"):
            if col in table_df.columns:
                table_df[col] = table_df[col].apply(lambda x: ", ".join(x) if isinstance(x, list) else str(x))
        table_df = table_df.rename(
            columns={
                "campaign_name": "Nama Kampanye",
                "cluster_method": "Metode",
                "size": "Jumlah Email",
                "top_terms": "Kata Kunci Utama",
                "top_domains": "Domain Teratas",
            }
        )
        show_cols = [c for c in ["Nama Kampanye", "Metode", "Jumlah Email", "Kata Kunci Utama", "Domain Teratas"] if c in table_df.columns]
        st.dataframe(table_df[show_cols], width="stretch", hide_index=True)

render_section_intro(
    "Peta Jaringan Interaktif (Pengirim - Domain - Tautan - Kampanye)",
    "Geser, perbesar, dan arahkan kursor ke titik jaringan untuk melihat bagaimana email penipuan saling terhubung melalui domain atau tautan yang sama.",
)

if nodes and edges:
    available_types = sorted({n.get("node_type", "unknown") for n in nodes})
    type_options_lbl = {t: NODE_TYPE_ID.get(t, t) for t in available_types}
    rev_type_lbl = {v: k for k, v in type_options_lbl.items()}

    sel_labels = st.multiselect(
        "Pilih Jenis Titik yang Ditampilkan",
        list(type_options_lbl.values()),
        default=list(type_options_lbl.values()),
    )
    sel_types = [rev_type_lbl[lbl] for lbl in sel_labels]

    filtered_nodes = [n for n in nodes if n.get("node_type") in sel_types][:140]
    node_ids = {n["id"] for n in filtered_nodes}
    filtered_edges = [e for e in edges if e["source"] in node_ids and e["target"] in node_ids]

    color_map_raw = {
        "campaign": PALETTE["danger"],
        "domain": PALETTE["warn"],
        "url": "#FB7185",
        "sender": PALETTE["accent"],
        "email": "#6E7681",
    }

    net = Network(height="520px", width="100%", bgcolor="#0B0F14", font_color="#E6EDF3")
    net.barnes_hut(gravity=-3200, central_gravity=0.32, spring_length=125)
    for n in filtered_nodes:
        ntype = n.get("node_type", "email")
        net.add_node(
            n["id"],
            label=str(n.get("label", n["id"]))[:28],
            color=color_map_raw.get(ntype, "#8B949E"),
            size=11 + min(24, int(n.get("degree", 1)) * 2),
            title=f"Jenis: {NODE_TYPE_ID.get(ntype, ntype)} | Koneksi: {n.get('degree', 1)} | Sentralitas: {n.get('degree_centrality', 0)}",
        )
    for e in filtered_edges:
        net.add_edge(e["source"], e["target"], title=e.get("relation", "terhubung"), color="rgba(155,166,178,0.30)")

    components.html(net.generate_html(), height=540, scrolling=False)

    g1, g2 = st.columns([0.9, 1.3], gap="large")
    with g1:
        type_counts = analytics.get("node_type_counts", {})
        if type_counts:
            t_df = pd.DataFrame([{"Jenis Titik": NODE_TYPE_ID.get(k, k), "Jumlah": v, "raw": k} for k, v in type_counts.items()])
            color_map_id = {NODE_TYPE_ID.get(k, k): v for k, v in color_map_raw.items()}
            fig_nt = px.pie(
                t_df,
                names="Jenis Titik",
                values="Jumlah",
                hole=0.58,
                color="Jenis Titik",
                color_discrete_map=color_map_id,
                title="Komposisi Jenis Titik dalam Peta Jaringan",
            )
            fig_nt.update_traces(textposition="inside", textinfo="percent")
            st.plotly_chart(style_figure(fig_nt, height=360, legend_pos="bottom"), width="stretch")

    with g2:
        top_deg = analytics.get("top_degree_nodes", [])
        if top_deg:
            deg_df = pd.DataFrame(top_deg).head(10).sort_values("degree")
            deg_df["label_ringkas"] = deg_df["label"].astype(str).str.slice(0, 32)
            deg_df["Jenis Titik"] = deg_df["node_type"].map(lambda x: NODE_TYPE_ID.get(x, x))
            color_map_id = {NODE_TYPE_ID.get(k, k): v for k, v in color_map_raw.items()}
            fig_deg = px.bar(
                deg_df,
                x="degree",
                y="label_ringkas",
                color="Jenis Titik",
                orientation="h",
                text="degree",
                color_discrete_map=color_map_id,
                title="10 Titik Pusat Infrastruktur Serangan Paling Terhubung",
            )
            fig_deg.update_traces(textposition="outside")
            fig_deg.update_layout(yaxis_title="", xaxis_title="Jumlah Koneksi", xaxis_range=[0, deg_df["degree"].max() * 1.18])
            st.plotly_chart(style_figure(fig_deg, height=360, legend_pos="top"), width="stretch")
else:
    st.info("Data peta jaringan ancaman belum tersedia. Jalankan Notebook 10 terlebih dahulu.")
