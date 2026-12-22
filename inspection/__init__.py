"""Inspection package for manufacturing drawing Bill of Characteristics (BoC) extraction and reporting."""

from .associate import INSPECTABLE_CLASSES, associate_characteristics
from .build3d import build_solid_from_features
from .detect import (
    DETECTION_CLASSES,
    YOLO_TAXONOMY_ALIASES,
    DetectedItem,
    detect_items,
    discover_yolo_weights,
    normalize_yolo_class,
    run_yolo_detection,
)
from .features import extract_features
from .feedback import (
    CLASS_TO_ID,
    default_feedback_dir,
    ensure_feedback_dataset,
    list_feedback_records,
    resolve_detection_class,
    save_correction,
)
from .ingest import IngestPageResult, Token, available_ocr_engines, ingest_drawing, merge_nearby_tokens
from .layout import LayoutView, TitleBlockMetadata, analyze_layout
from .parser import (
    DimensionSpec,
    GDTFrame,
    GeneralToleranceLookup,
    get_general_tolerance,
    parse_dimension,
    parse_gdt_frame,
    parse_general_tolerance,
    parse_text,
)
from .report import (
    EXCEL_COLUMNS,
    build_report_rows,
    collect_assumptions,
    export_excel,
    export_json,
    export_pdf,
    generate_inspection_reports,
    recalculate_and_verify_xlsx,
    suggest_inspection_method,
)
from .validate import CLASS_COLORS, render_debug_overlay, validate_items
from .validate3d import (
    check_bounding_box,
    check_material_weight,
    export_glb_from_stl,
    lookup_material_density,
    parse_drawing_weight_grams,
    reproject_and_score,
    validate_3d_model,
)
from .mechanical_standards import (
    compute_iso68_thread_geometry,
    involute_gear_profile_points,
    lookup_din6885_keyway,
    lookup_retaining_ring_groove,
    parse_keyway_callout,
    parse_thread_callout,
)
from .geometry2d import (
    chain_segments_into_loops,
    clean_polygon_points,
    clip_polygon_to_bounds,
    extract_loop_hierarchy,
    offset_polygon,
    point_to_polygon_distance,
    polygon_contains_point,
    polygon_contains_polygon,
    polygon_iou,
    validate_hole_positions_in_profile,
)
from .hatch_section import extract_hatched_material_polygons, find_hatch_lines, find_mirrored_section_pairs
from .mesh_qa import clean_trimesh, inspect_mesh_quality
from .pdf_vector_extract import decode_cad_symbol_text, extract_pdf_vector_data
from .revolved_solver import solve_revolved_section_from_pdf
from .preview3d import pyvista_available, render_mesh_multiview_preview
from .spatial_index import SpatialRectIndex, chamfer_surface_distance, optimal_assign_cost_matrix
from .vector_loops import extract_dxf_closed_profiles, extract_pdf_view_vector_outline
from .views import VIEW_TYPES, analyze_views, parse_view_scale

__all__ = [
    "CLASS_COLORS",
    "DETECTION_CLASSES",
    "DetectedItem",
    "DimensionSpec",
    "EXCEL_COLUMNS",
    "GDTFrame",
    "GeneralToleranceLookup",
    "INSPECTABLE_CLASSES",
    "IngestPageResult",
    "LayoutView",
    "TitleBlockMetadata",
    "VIEW_TYPES",
    "YOLO_TAXONOMY_ALIASES",
    "analyze_layout",
    "analyze_views",
    "associate_characteristics",
    "available_ocr_engines",
    "SpatialRectIndex",
    "chamfer_surface_distance",
    "clean_trimesh",
    "decode_cad_symbol_text",
    "extract_hatched_material_polygons",
    "extract_pdf_vector_data",
    "find_hatch_lines",
    "find_mirrored_section_pairs",
    "inspect_mesh_quality",
    "optimal_assign_cost_matrix",
    "pyvista_available",
    "render_mesh_multiview_preview",
    "solve_revolved_section_from_pdf",
    "build_report_rows",
    "build_solid_from_features",
    "chain_segments_into_loops",
    "check_bounding_box",
    "check_material_weight",
    "clean_polygon_points",
    "clip_polygon_to_bounds",
    "collect_assumptions",
    "detect_items",
    "discover_yolo_weights",
    "export_excel",
    "export_glb_from_stl",
    "export_json",
    "export_pdf",
    "extract_features",
    "extract_loop_hierarchy",
    "generate_inspection_reports",
    "get_general_tolerance",
    "ingest_drawing",
    "lookup_material_density",
    "merge_nearby_tokens",
    "normalize_yolo_class",
    "offset_polygon",
    "parse_dimension",
    "parse_drawing_weight_grams",
    "parse_gdt_frame",
    "parse_general_tolerance",
    "parse_text",
    "parse_view_scale",
    "point_to_polygon_distance",
    "polygon_contains_point",
    "polygon_contains_polygon",
    "polygon_iou",
    "recalculate_and_verify_xlsx",
    "render_debug_overlay",
    "reproject_and_score",
    "run_yolo_detection",
    "suggest_inspection_method",
    "validate_3d_model",
    "validate_hole_positions_in_profile",
    "validate_items",
]
