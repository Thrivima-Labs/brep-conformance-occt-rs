//! The `occt-rs` adapter for the `brep-conformance` B-rep protocol.
//!
//! Each supported function answers with one native call of `OCCT-Rust`, strictly
//! following `doc/contract.md#what-an-adapter-may-do`.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, TAU};
use std::io;
use std::sync::Arc;

use brep_protocol::model::{Frame, PathSeg, Primitive, Side, Spline, Vec3};
use brep_protocol::profile::{Profile, Seg};
use brep_protocol::{
    Display, DisplayEdge, DisplayFace, Kernel, Meeting, Mesh, Projection, Refusal, serve,
};

use occt_bnd::{BndBox, brep_bnd_lib};
use occt_bop::interference::{betti_numbers, boundary_normals, section_area, solid_interference};
use occt_bop::{Common, Cut, Defeaturing, Fuse, SectionApi, SplitterApi};
use occt_brepbuilder::{MakeEdge, MakeFace, MakeSolid, MakeVertex, MakeWire};
use occt_brepbuilder2::brep_lib::curves::build_curve3d;
use occt_brepbuilder2::brep_lib::regularity::{SLProps, orient_closed_solid};
use occt_brepbuilder2::gcpnts::QuasiUniformDeflection;
use occt_brepbuilder2::modifier::Transform;
use occt_brepfill::api::{MakePipe, MakePipeShell, ThruSections};
use occt_check::Analyzer;
use occt_classify::brep_class3d::{ShapeIntersector, SolidClassifier};
use occt_extrema2::brep_extrema::DistShapeShape;
use occt_extrema2::gen_ext_ps::{ExtAlgo, ExtFlag};
use occt_fillet::{
    BlendSection, MakeChamfer, MakeFillet, fillet_faces, fillet_g2, fillet_setback,
    fillet_setback_g2, full_round,
};
use occt_geom::geom2d::{Curve2d, GeomCurve2d, Line2d};
use occt_geom::{
    BSplineCurve, BezierCurve, Circle, Curve, CylindricalSurface, GeomCurve, GeomSurface, Plane,
    Surface,
};
use occt_gp::{
    Ax1, Ax2, Ax2d, Ax3, Dir, Dir2d, GTrsf, Lin, Mat, Pln, Pnt, Pnt2d, Trsf, Vec3 as GpVec, XYZ,
    elclib,
};
use occt_gprop::{GProps, brep_gprop};
use occt_hlr::hlralgo::Projector;
use occt_hlr::hlrbrep::{HlrAlgo, HlrEdge2d, HlrEdge2dKind, HlrToShape};
use occt_io::{read_step, write_step};
use occt_mesh::cslib;
use occt_mesh::{IncrementalMesh, Triangulation};
use occt_offset::{
    DraftAngle, JoinType, MakeOffset, MakeOffsetShape, MakeThickSolid, MoveFaces, OffsetMode,
};
use occt_prim::api::{MakeBox, MakeOneAxis};
use occt_prim::prism::MakePrism;
use occt_prim::revol::MakeRevol;
use occt_prim::slab::MakeSlab;
use occt_projapprox::brep_convert::gtransform;
use occt_sewing::Sewing;
use occt_shapeanalysis::shape_analysis::ShapeAnalysisSurface;
use occt_topo::brep::tool as bt;
use occt_topo::top_exp;
use occt_topo::{Builder, Edge, Explorer, Face, Orientation, Shape, ShapeEnum, Shell, State, Wire};

const KERNEL_VERSION: &str = "0.1.0-9e779b6";
const TOL: f64 = 1e-7;
const PICK_TOL: f64 = 1e-6; // 10 * ε per contract

fn fail<E: std::fmt::Display>(e: E) -> Refusal {
    Refusal::failed(e.to_string())
}

fn pnt(p: Vec3) -> Pnt {
    Pnt::new(p[0], p[1], p[2])
}

fn dir(d: Vec3) -> Result<Dir, Refusal> {
    Dir::new(d[0], d[1], d[2]).map_err(|_| Refusal::invalid("a direction of length zero"))
}

fn xyz(p: Pnt) -> Vec3 {
    [p.x(), p.y(), p.z()]
}

fn dir_xyz(d: Dir) -> Vec3 {
    [d.x(), d.y(), d.z()]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn along(o: Vec3, d: Vec3, s: f64) -> Vec3 {
    [o[0] + d[0] * s, o[1] + d[1] * s, o[2] + d[2] * s]
}

fn turn(v: Vec3, axis: Vec3, angle: f64) -> Vec3 {
    let (s, c) = angle.sin_cos();
    let k_dot_v = dot(axis, v);
    let k_cross_v = cross(axis, v);
    [
        v[0] * c + k_cross_v[0] * s + axis[0] * k_dot_v * (1.0 - c),
        v[1] * c + k_cross_v[1] * s + axis[1] * k_dot_v * (1.0 - c),
        v[2] * c + k_cross_v[2] * s + axis[2] * k_dot_v * (1.0 - c),
    ]
}

fn axes(f: &Frame) -> Result<Ax2, Refusal> {
    Ax2::new(pnt(f.origin), dir(f.z)?, dir(f.x)?)
        .map_err(|e| Refusal::invalid(format!("invalid frame: {e}")))
}

fn has_solid(s: &Shape) -> bool {
    Explorer::find(s, ShapeEnum::Solid).more()
}

fn one_loop(profile: &Profile) -> Result<&[Seg], Refusal> {
    if profile.loops.len() != 1 {
        return Err(Refusal::unsupported(
            "a profile with holes is not supported here",
        ));
    }
    Ok(&profile.loops[0])
}

struct SketchPlane {
    o: Vec3,
    x: Vec3,
    y: Vec3,
}

impl SketchPlane {
    fn at(&self, uv: [f64; 2]) -> Pnt {
        Pnt::new(
            self.o[0] + uv[0] * self.x[0] + uv[1] * self.y[0],
            self.o[1] + uv[0] * self.x[1] + uv[1] * self.y[1],
            self.o[2] + uv[0] * self.x[2] + uv[1] * self.y[2],
        )
    }
}

fn knots_and_mults(flat: &[f64]) -> (Vec<f64>, Vec<i32>) {
    let mut knots = Vec::new();
    let mut mults = Vec::new();
    for &k in flat {
        if knots.last().is_some_and(|&prev| prev == k) {
            *mults.last_mut().unwrap() += 1;
        } else {
            knots.push(k);
            mults.push(1);
        }
    }
    (knots, mults)
}

fn periodic_spline(sp: &Spline, plane: &SketchPlane) -> Result<Arc<Curve>, Refusal> {
    let deg = sp.degree;
    if sp.ctrl.len() <= deg {
        return Err(Refusal::invalid(
            "a periodic spline needs more points than its degree",
        ));
    }
    let n = sp.ctrl.len() - deg;
    let poles: Vec<Pnt> = sp.ctrl[..n].iter().map(|&uv| plane.at(uv)).collect();
    let end = (deg + n + 1).min(sp.knots.len());
    let (knots, mults) = knots_and_mults(&sp.knots[deg..end]);
    let curve = BSplineCurve::new(poles, knots, mults, deg as i32, true).map_err(fail)?;
    Ok(Arc::new(Curve::BSpline(curve)))
}

fn loop_wire(lp: &[Seg], plane: &SketchPlane) -> Result<Wire, Refusal> {
    let normal = dir(cross(plane.x, plane.y))?;
    let mut edges = Vec::with_capacity(lp.len());
    for seg in lp {
        let edge = match seg {
            Seg::Line { a, b } => MakeEdge::from_points(&plane.at(*a), &plane.at(*b))
                .map_err(fail)?
                .edge()
                .map_err(fail)?
                .clone(),
            Seg::Spline(sp) => {
                let c = periodic_spline(sp, plane)?;
                MakeEdge::curve(&c)
                    .map_err(fail)?
                    .edge()
                    .map_err(fail)?
                    .clone()
            }
            Seg::Conic { a, apex, b, w } => {
                let poles = vec![plane.at(*a), plane.at(*apex), plane.at(*b)];
                let weights = vec![1.0, *w, 1.0];
                let c = Arc::new(Curve::Bezier(
                    BezierCurve::new_rational(poles, weights).map_err(fail)?,
                ));
                MakeEdge::curve(&c)
                    .map_err(fail)?
                    .edge()
                    .map_err(fail)?
                    .clone()
            }
            Seg::Gn { .. } => {
                return Err(Refusal::unsupported("a gn segment is not supported"));
            }
            Seg::Arc {
                center,
                radius,
                start,
                sweep,
            } => {
                if !radius.is_finite() || *radius <= 0.0 {
                    return Err(Refusal::invalid("non-positive arc radius"));
                }
                let n = if *sweep >= 0.0 {
                    normal
                } else {
                    normal.reversed()
                };
                let ax = Ax2::new(plane.at(*center), n, dir(plane.x)?).map_err(fail)?;
                let circ = Arc::new(Curve::Circle(Circle::new(ax, *radius).map_err(fail)?));
                if sweep.abs() > TAU + 1e-12 {
                    // Translate an arc sweeping past a full turn into consecutive pieces so the
                    // overlapping arc geometry is preserved faithfully for the kernel.
                    let mut rem = sweep.abs();
                    let mut u = if *sweep > 0.0 { *start } else { -(*start) };
                    while rem > 1e-12 {
                        let step = rem.min(PI);
                        let piece = MakeEdge::curve_params(&circ, u, u + step)
                            .map_err(fail)?
                            .edge()
                            .map_err(fail)?
                            .clone();
                        edges.push(piece);
                        u += step;
                        rem -= step;
                    }
                    continue;
                } else if sweep.abs() >= TAU - 1e-12 {
                    MakeEdge::curve(&circ)
                        .map_err(fail)?
                        .edge()
                        .map_err(fail)?
                        .clone()
                } else if *sweep > 0.0 {
                    MakeEdge::curve_params(&circ, *start, *start + *sweep)
                        .map_err(fail)?
                        .edge()
                        .map_err(fail)?
                        .clone()
                } else {
                    // For clockwise arc with reversed normal, parameter angle runs in opposite sign.
                    let u0 = -(*start);
                    let u1 = u0 + sweep.abs();
                    MakeEdge::curve_params(&circ, u0, u1)
                        .map_err(fail)?
                        .edge()
                        .map_err(fail)?
                        .clone()
                }
            }
            _ => return Err(Refusal::unsupported("unknown profile segment kind")),
        };
        edges.push(edge);
    }
    let mw = MakeWire::from_edges(&edges).map_err(fail)?;
    Ok(mw.wire().map_err(fail)?.clone())
}

fn profile_face(profile: &Profile, o: Vec3, x: Vec3, y: Vec3) -> Result<Face, Refusal> {
    if profile.loops.is_empty() {
        return Err(Refusal::invalid("a profile with no loop"));
    }
    let plane = SketchPlane { o, x, y };
    let normal = dir(cross(x, y))?;
    let ax3 = Ax3::new(pnt(o), normal, dir(x)?).map_err(fail)?;
    let surf = Arc::new(Surface::Plane(Plane::new(ax3)));
    let outer = loop_wire(&profile.loops[0], &plane)?;
    let mut holes = Vec::with_capacity(profile.loops.len() - 1);
    for hole in &profile.loops[1..] {
        holes.push(loop_wire(hole, &plane)?);
    }
    MakeFace::planar_profile(&surf, &outer, &holes).map_err(fail)
}

fn make_screw(f: &Frame, profile: &Profile, rise: f64, angle: f64) -> Result<Shape, Refusal> {
    let ax3 = Ax3::new(pnt(f.origin), dir(f.z)?, dir(f.x)?).map_err(fail)?;
    let cyl = Arc::new(Surface::Cylinder(
        CylindricalSurface::new(ax3, 1.0).map_err(fail)?,
    ));
    let d2 = Dir2d::new(1.0, rise).map_err(fail)?;
    let line2d = Arc::new(Curve2d::Line(Line2d::new(Ax2d::new(
        Pnt2d::new(0.0, 0.0),
        d2,
    ))));
    let len = angle * (1.0_f64).hypot(rise);
    let edge = MakeEdge::pcurve_params(&line2d, &cyl, 0.0, len)
        .map_err(fail)?
        .edge()
        .map_err(fail)?
        .clone();
    build_curve3d(&edge, TOL, occt_geom::Shape::C1, 14, 100).map_err(fail)?;
    let spine = MakeWire::from_edges(std::slice::from_ref(&edge))
        .map_err(fail)?
        .wire()
        .map_err(fail)?
        .clone();
    let prof_wire = loop_wire(
        one_loop(profile)?,
        &SketchPlane {
            o: f.origin,
            x: f.x,
            y: f.z,
        },
    )?;
    let mut pipe = MakePipeShell::new(&spine);
    pipe.set_mode_binormal(&dir(f.z)?).map_err(fail)?;
    pipe.set_tolerance(TOL, TOL, 1e-6);
    let first_v = top_exp::first_vertex(&edge, true);
    pipe.add_at(&prof_wire.into_shape(), &first_v, false, false)
        .map_err(fail)?;
    pipe.build().map_err(fail)?;
    if !pipe.is_done() || !pipe.make_solid().map_err(fail)? {
        return Err(Refusal::failed("pipe shell did not close into a solid"));
    }
    Ok(pipe.shape().clone())
}

fn make_sweep(f: &Frame, profile: &Profile, path: &[PathSeg]) -> Result<Shape, Refusal> {
    let face = profile_face(profile, f.origin, f.x, f.y)?;
    let mut cur = f.origin;
    let mut fx = f.x;
    let fy = f.y;
    let mut fz = f.z;
    let mut edges = Vec::with_capacity(path.len());
    for piece in path {
        match *piece {
            PathSeg::Line { length } => {
                let end = along(cur, fz, length);
                let e = MakeEdge::from_points(&pnt(cur), &pnt(end))
                    .map_err(fail)?
                    .edge()
                    .map_err(fail)?
                    .clone();
                edges.push(e);
                cur = end;
            }
            PathSeg::Arc { radius, angle } => {
                let centre = along(cur, fx, radius);
                let radial = sub(cur, centre);
                let end = add(centre, turn(radial, fy, angle));
                let n = if angle > 0.0 {
                    dir(fy)?
                } else {
                    dir(fy)?.reversed()
                };
                let x_start = dir(radial)?;
                let ax = Ax2::new(pnt(centre), n, x_start).map_err(fail)?;
                let circ = Arc::new(Curve::Circle(Circle::new(ax, radius).map_err(fail)?));
                let e = MakeEdge::curve_params(&circ, 0.0, angle.abs())
                    .map_err(fail)?
                    .edge()
                    .map_err(fail)?
                    .clone();
                edges.push(e);
                cur = end;
                fx = turn(fx, fy, angle);
                fz = turn(fz, fy, angle);
            }
        }
    }
    let spine = MakeWire::from_edges(&edges)
        .map_err(fail)?
        .wire()
        .map_err(fail)?
        .clone();
    let mut pipe = MakePipe::new(&spine, face.as_shape()).map_err(fail)?;
    pipe.build();
    if !pipe.is_done() {
        return Err(Refusal::failed("sweep failed"));
    }
    Ok(pipe.shape().clone())
}

fn make_sweep_path(
    f: &Frame,
    profile: &Profile,
    path: &brep_protocol::path::PathCurve,
    twist: f64,
) -> Result<Shape, Refusal> {
    let poles: Vec<Pnt> = path
        .ctrl
        .iter()
        .map(|c| {
            Pnt::new(
                f.origin[0] + c[0] * f.x[0] + c[1] * f.y[0] + c[2] * f.z[0],
                f.origin[1] + c[0] * f.x[1] + c[1] * f.y[1] + c[2] * f.z[1],
                f.origin[2] + c[0] * f.x[2] + c[1] * f.y[2] + c[2] * f.z[2],
            )
        })
        .collect();
    let (knots, mults) = knots_and_mults(&path.knots);
    let curve = Arc::new(Curve::BSpline(
        BSplineCurve::new(poles, knots, mults, path.degree as i32, false).map_err(fail)?,
    ));
    let edge = MakeEdge::curve(&curve)
        .map_err(fail)?
        .edge()
        .map_err(fail)?
        .clone();
    let spine = MakeWire::from_edges(&[edge])
        .map_err(fail)?
        .wire()
        .map_err(fail)?
        .clone();
    let mut pipe = MakePipeShell::new(&spine);
    pipe.set_rotation_minimizing_twist(twist).map_err(fail)?;
    pipe.set_tolerance(TOL, TOL, 1e-6);
    let prof_wire = loop_wire(
        one_loop(profile)?,
        &SketchPlane {
            o: f.origin,
            x: f.x,
            y: f.y,
        },
    )?;
    pipe.add(&prof_wire.into_shape(), false, false)
        .map_err(fail)?;
    pipe.build().map_err(fail)?;
    if !pipe.is_done() || !pipe.make_solid().map_err(fail)? {
        return Err(Refusal::failed("sweep_path failed"));
    }
    Ok(pipe.shape().clone())
}

fn mass_props(s: &Shape) -> Result<GProps, Refusal> {
    let (props, _) = brep_gprop::volume_properties_full(s, 1e-9, false).map_err(fail)?;
    Ok(props)
}

fn edges_at(s: &Shape, points: &[Vec3]) -> Result<Vec<Edge>, Refusal> {
    let mut out = Vec::with_capacity(points.len());
    for &p in points {
        let v = MakeVertex::new(&pnt(p)).into_shape();
        let mut best: Option<(f64, Edge)> = None;
        let mut ex = Explorer::find(s, ShapeEnum::Edge);
        while ex.more() {
            let e = Edge::from_shape_unchecked(ex.current().clone());
            ex.next();
            if bt::degenerated(&e) {
                continue;
            }
            if let Ok(dist) = DistShapeShape::new(e.as_shape(), &v, ExtFlag::Min, ExtAlgo::Grad, 1)
                && let Ok(d) = dist.value()
                && best.as_ref().is_none_or(|(bd, _)| d < *bd)
            {
                best = Some((d, e));
            }
        }
        match best {
            Some((d, e)) if d <= PICK_TOL => out.push(e),
            _ => return Err(Refusal::invalid(format!("no edge passes through {p:?}"))),
        }
    }
    Ok(out)
}

fn faces_at(s: &Shape, points: &[Vec3]) -> Result<Vec<Face>, Refusal> {
    let mut out = Vec::with_capacity(points.len());
    for &p in points {
        let v = MakeVertex::new(&pnt(p)).into_shape();
        let mut best: Option<(f64, Face)> = None;
        let mut on: Vec<Face> = Vec::new();
        let mut ex = Explorer::find(s, ShapeEnum::Face);
        while ex.more() {
            let f = Face::from_shape_unchecked(ex.current().clone());
            ex.next();
            if let Ok(dist) = DistShapeShape::new(f.as_shape(), &v, ExtFlag::Min, ExtAlgo::Grad, 1)
                && let Ok(d) = dist.value()
            {
                if d <= PICK_TOL && !on.iter().any(|o| o.as_shape().is_same(f.as_shape())) {
                    on.push(f.clone());
                }
                if best.as_ref().is_none_or(|(bd, _)| d < *bd) {
                    best = Some((d, f));
                }
            }
        }
        let Some((d, f)) = best else {
            return Err(Refusal::invalid(format!("no face passes through {p:?}")));
        };
        if d > PICK_TOL {
            return Err(Refusal::invalid(format!("no face passes through {p:?}")));
        }
        if on.len() > 1 {
            return Err(Refusal::unsupported(
                "a point on an edge or a vertex, where several faces meet",
            ));
        }
        out.push(f);
    }
    Ok(out)
}

fn face_outward_normal(face: &Face, uv: Pnt2d) -> Option<Vec3> {
    let (Some(surf), loc) = bt::surface(face) else {
        return None;
    };
    let (_, Some(d)) = cslib::norm_estim(&surf, &uv, 1e-9) else {
        return None;
    };
    let tr = loc.transformation();
    let mut n = d.transformed(tr);
    let flip = (face.orientation() == Orientation::Reversed) ^ tr.is_negative();
    if flip {
        n = n.reversed();
    }
    Some(dir_xyz(n))
}

fn same_surface(a: &Face, b: &Face) -> bool {
    let (Some(sa), la) = bt::surface(a) else {
        return false;
    };
    let (Some(sb), lb) = bt::surface(b) else {
        return false;
    };
    let ta = la.transformation();
    let tb = lb.transformation();
    if Arc::ptr_eq(&sa, &sb) && la == lb {
        return true;
    }
    let d_tol = 1e-7;
    let a_tol = 1e-12;
    let same_line = |x: Ax1, y: Ax1| -> bool {
        if !x.direction().is_parallel(y.direction(), a_tol) {
            return false;
        }
        let v = GpVec::from_points(x.location(), y.location());
        v.crossed(&GpVec::from_dir(x.direction())).magnitude() <= d_tol
    };
    match (sa.as_ref(), sb.as_ref()) {
        (Surface::Plane(pa), Surface::Plane(pb)) => {
            let ax_a = pa.position().axis().transformed(ta);
            let ax_b = pb.position().axis().transformed(tb);
            ax_a.direction().is_parallel(ax_b.direction(), a_tol)
                && GpVec::from_points(ax_a.location(), ax_b.location())
                    .dot(&GpVec::from_dir(ax_a.direction()))
                    .abs()
                    <= d_tol
        }
        (Surface::Cylinder(ca), Surface::Cylinder(cb)) => {
            let ax_a = ca.position().axis().transformed(ta);
            let ax_b = cb.position().axis().transformed(tb);
            same_line(ax_a, ax_b) && (ca.radius() - cb.radius()).abs() <= d_tol
        }
        (Surface::Cone(ca), Surface::Cone(cb)) => {
            let ax_a = ca.position().axis().transformed(ta);
            let ax_b = cb.position().axis().transformed(tb);
            let apex_a = ca.apex().transformed(ta);
            let apex_b = cb.apex().transformed(tb);
            same_line(ax_a, ax_b)
                && apex_a.distance(&apex_b) <= d_tol
                && (ca.semi_angle().abs() - cb.semi_angle().abs()).abs() <= a_tol
        }
        (Surface::Sphere(sa), Surface::Sphere(sb)) => {
            let ca = sa.position().location().transformed(ta);
            let cb = sb.position().location().transformed(tb);
            ca.distance(&cb) <= d_tol && (sa.radius() - sb.radius()).abs() <= d_tol
        }
        (Surface::Torus(ta_s), Surface::Torus(tb_s)) => {
            let ax_a = ta_s.position().axis().transformed(ta);
            let ax_b = tb_s.position().axis().transformed(tb);
            same_line(ax_a, ax_b)
                && ax_a.location().distance(ax_b.location()) <= d_tol
                && (ta_s.major_radius() - tb_s.major_radius()).abs() <= d_tol
                && (ta_s.minor_radius() - tb_s.minor_radius()).abs() <= d_tol
        }
        _ => false,
    }
}

fn edge_turn(edge: &Edge, a: &Face, b: &Face, params: &[f64]) -> Option<[f64; 2]> {
    let (Some(c3d), f3, l3) = bt::curve_transformed(edge).ok()? else {
        return None;
    };
    let (Some(pc_a), _, _, _) = bt::curve_on_surface(edge, a) else {
        return None;
    };
    let (Some(pc_b), _, _, _) = bt::curve_on_surface(edge, b) else {
        return None;
    };
    let mut range: Option<[f64; 2]> = None;
    for &t in params {
        if t < f3 - 1e-9 || t > l3 + 1e-9 {
            continue;
        }
        let Ok(uv_a) = pc_a.value(t) else { continue };
        let Ok(uv_b) = pc_b.value(t) else { continue };
        let Some(na) = face_outward_normal(a, uv_a) else {
            continue;
        };
        let Some(nb) = face_outward_normal(b, uv_b) else {
            continue;
        };
        let Ok(d1) = c3d.d1(t) else { continue };
        let mag = d1.d1.magnitude();
        if mag <= TOL {
            continue;
        }
        let mut tang = [d1.d1.x() / mag, d1.d1.y() / mag, d1.d1.z() / mag];
        if edge.orientation() == Orientation::Reversed {
            tang = [-tang[0], -tang[1], -tang[2]];
        }
        let ang = dot(cross(na, nb), tang).atan2(dot(na, nb));
        range = Some(match range {
            None => [ang, ang],
            Some([lo, hi]) => [lo.min(ang), hi.max(ang)],
        });
    }
    range
}

#[allow(clippy::too_many_arguments)]
fn split_apexes(
    face: &Face,
    tri: &Triangulation,
    rel: Option<&Trsf>,
    positions: &mut Vec<Vec3>,
    normals: &mut Vec<Vec3>,
    triangles: &mut [[u32; 3]],
) {
    #[derive(Clone, Copy)]
    struct Span {
        u0: f64,
        v0: f64,
        du: f64,
        dv: f64,
    }
    let mut spans: Vec<Span> = Vec::new();
    let mut ex = Explorer::find(face.as_shape(), ShapeEnum::Edge);
    while ex.more() {
        let edge = Edge::from_shape_unchecked(ex.current().clone());
        ex.next();
        if !bt::degenerated(&edge) {
            continue;
        }
        let (Some(pc), p0, p1, _) = bt::curve_on_surface(&edge, face) else {
            continue;
        };
        let (Ok(first), Ok(last)) = (pc.value(p0), pc.value(p1)) else {
            continue;
        };
        spans.push(Span {
            u0: first.x(),
            v0: first.y(),
            du: last.x() - first.x(),
            dv: last.y() - first.y(),
        });
    }
    if spans.is_empty() {
        return;
    }
    let mut line: BTreeMap<u32, Span> = BTreeMap::new();
    for (idx, uv) in tri.uv_nodes.iter().enumerate() {
        for &span in &spans {
            let len2 = span.du * span.du + span.dv * span.dv;
            let (pu, pv) = (uv.x() - span.u0, uv.y() - span.v0);
            let on_span = if len2 > 0.0 {
                let t = (pu * span.du + pv * span.dv) / len2;
                let perp = (pu * span.dv - pv * span.du).abs() / len2.sqrt();
                (-1e-6..=1.0 + 1e-6).contains(&t) && perp <= 1e-6
            } else {
                pu.hypot(pv) <= 1e-6
            };
            if on_span {
                line.insert(idx as u32, span);
                break;
            }
        }
    }
    if line.is_empty() {
        return;
    }
    let (Some(surf), loc) = bt::surface(face) else {
        return;
    };
    let mut tr = *loc.transformation();
    if let Some(r) = rel {
        tr = r.multiplied(&tr);
    }
    let mut done: BTreeSet<u32> = BTreeSet::new();
    for t in triangles.iter_mut() {
        for k in 0..3 {
            let a = t[k];
            let others = [t[(k + 1) % 3], t[(k + 2) % 3]];
            let Some(&span) = line.get(&a) else { continue };
            if line.contains_key(&others[0]) || line.contains_key(&others[1]) {
                continue;
            }
            let (Some(&m0), Some(&m1)) = (
                tri.uv_nodes.get(others[0] as usize),
                tri.uv_nodes.get(others[1] as usize),
            ) else {
                continue;
            };
            let mu = 0.5 * (m0.x() + m1.x());
            let mv = 0.5 * (m0.y() + m1.y());
            let len2 = span.du * span.du + span.dv * span.dv;
            let t_along = if len2 > 0.0 {
                ((mu - span.u0) * span.du + (mv - span.v0) * span.dv) / len2
            } else {
                0.0
            };
            let u = span.u0 + t_along * span.du;
            let v = span.v0 + t_along * span.dv;
            let d = match cslib::norm_estim(&surf, &Pnt2d::new(u, v), 1e-9) {
                (_, Some(dir)) => dir,
                _ => {
                    let Ok(d2) = surf.d2(u, v) else { continue };
                    let (true, _, Some(dir)) =
                        cslib::normal_d2(&d2.d1u, &d2.d1v, &d2.d2u, &d2.d2v, &d2.d2uv, TOL)
                    else {
                        continue;
                    };
                    dir
                }
            };
            let mut n = dir_xyz(d.transformed(&tr));
            let way = add(normals[others[0] as usize], normals[others[1] as usize]);
            if dot(n, way) < 0.0 {
                n = [-n[0], -n[1], -n[2]];
            }
            if done.contains(&a) {
                positions.push(positions[a as usize]);
                normals.push(n);
                t[k] = (positions.len() - 1) as u32;
            } else {
                done.insert(a);
                normals[a as usize] = n;
            }
        }
    }
}

fn sample_hlr_edge(e: &HlrEdge2d, tol: f64) -> Vec<[f64; 2]> {
    match &e.kind {
        HlrEdge2dKind::Line(_) => vec![[e.p_start.x(), e.p_start.y()], [e.p_end.x(), e.p_end.y()]],
        HlrEdge2dKind::Polyline(pts) => pts.iter().map(|p| [p.x(), p.y()]).collect(),
        HlrEdge2dKind::Circle(c) => {
            let r = c.radius().max(1e-9);
            let step = (2.0 * (1.0 - (tol / r).min(0.5)).acos()).clamp(1e-3, PI / 4.0);
            let n = (((e.u2 - e.u1).abs() / step).ceil() as usize).clamp(2, 4096);
            (0..=n)
                .map(|i| {
                    let u = e.u1 + (e.u2 - e.u1) * (i as f64 / n as f64);
                    let p = elclib::value_circ2d(u, c);
                    [p.x(), p.y()]
                })
                .collect()
        }
        HlrEdge2dKind::Ellipse(el) => {
            let r = el.major_radius().max(1e-9);
            let step = (2.0 * (1.0 - (tol / r).min(0.5)).acos()).clamp(1e-3, PI / 4.0);
            let n = (((e.u2 - e.u1).abs() / step).ceil() as usize).clamp(2, 4096);
            (0..=n)
                .map(|i| {
                    let u = e.u1 + (e.u2 - e.u1) * (i as f64 / n as f64);
                    let p = elclib::value_elips2d(u, el);
                    [p.x(), p.y()]
                })
                .collect()
        }
    }
}

struct OcctRs;

impl Kernel for OcctRs {
    type Solid = Shape;

    fn name(&self) -> String {
        "occt-rs".into()
    }

    fn version(&self) -> String {
        KERNEL_VERSION.into()
    }

    fn tolerance(&self) -> f64 {
        TOL
    }

    fn configuration(&self) -> String {
        "tolerances 1e-7 mm where a call takes one; volumes and areas integrated adaptively to 1e-9 via volume_properties_full and surface_properties_full; meshes at angular deflection 0.5 rad".into()
    }

    fn supports(&self) -> Vec<String> {
        [
            "box",
            "cylinder",
            "sphere",
            "torus",
            "cone",
            "extrude",
            "revolve",
            "screw",
            "loft",
            "loft_through",
            "sweep",
            "sweep_path",
            "slab",
            "union",
            "intersection",
            "difference",
            "union_all",
            "difference_all",
            "fillet",
            "fillet_radii",
            "fillet_variable",
            "fillet_conic",
            "fillet_g2",
            "fillet_setback",
            "fillet_setback_g2",
            "fillet_faces",
            "full_round",
            "chamfer",
            "chamfer_two",
            "chamfer_distances",
            "offset",
            "offset_faces",
            "delete_faces",
            "move_faces",
            "thicken",
            "shell",
            "draft",
            "write_step",
            "sew",
            "read_step",
            "volume",
            "area",
            "classify",
            "closest",
            "normal",
            "curvature",
            "check",
            "centroid",
            "inertia",
            "distance",
            "interference",
            "betti",
            "section",
            "section_area",
            "project",
            "bounding_box",
            "split",
            "mesh",
            "display",
            "raycast",
            "transform",
            "affine",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    }

    fn make(&mut self, p: &Primitive) -> Result<Shape, Refusal> {
        match p {
            Primitive::Box { frame, size } => {
                Ok(MakeBox::from_axes(axes(frame)?, size[0], size[1], size[2])
                    .solid()
                    .map_err(fail)?
                    .into_shape())
            }
            Primitive::Cylinder {
                frame,
                radius,
                height,
            } => Ok(MakeOneAxis::cylinder_axes(axes(frame)?, *radius, *height)
                .solid()
                .map_err(fail)?
                .into_shape()),
            Primitive::Sphere { frame, radius } => {
                Ok(MakeOneAxis::sphere_axes(axes(frame)?, *radius)
                    .solid()
                    .map_err(fail)?
                    .into_shape())
            }
            Primitive::Torus {
                frame,
                major,
                minor,
            } => Ok(MakeOneAxis::ring_torus_axes(axes(frame)?, *major, *minor)
                .map_err(|e| Refusal::invalid(e.to_string()))?
                .solid()
                .map_err(fail)?
                .into_shape()),
            Primitive::Cone {
                frame,
                bottom,
                top,
                height,
            } => Ok(MakeOneAxis::cone_axes(axes(frame)?, *bottom, *top, *height)
                .map_err(fail)?
                .solid()
                .map_err(fail)?
                .into_shape()),
            Primitive::Extrude {
                frame,
                profile,
                height,
            } => {
                let face = profile_face(profile, frame.origin, frame.x, frame.y)?;
                let v = GpVec::new(
                    frame.z[0] * height,
                    frame.z[1] * height,
                    frame.z[2] * height,
                );
                let prism = MakePrism::new(face.as_shape(), &v, false, true).map_err(fail)?;
                Ok(prism.shape)
            }
            Primitive::Revolve {
                frame,
                profile,
                angle,
            } => {
                let face = profile_face(profile, frame.origin, frame.x, frame.z)?;
                let ax = Ax1::new(pnt(frame.origin), dir(frame.z)?);
                let rev = MakeRevol::new(face.as_shape(), &ax, *angle, true).map_err(fail)?;
                Ok(rev.shape().clone())
            }
            Primitive::Screw {
                frame,
                profile,
                rise,
                angle,
            } => make_screw(frame, profile, *rise, *angle),
            Primitive::Sweep {
                frame,
                profile,
                path,
            } => make_sweep(frame, profile, path),
            Primitive::SweepPath {
                frame,
                profile,
                path,
                twist,
            } => make_sweep_path(frame, profile, path, *twist),
            Primitive::Loft {
                frame,
                profile,
                height,
                top,
                ..
            } => {
                let mut loft = ThruSections::new(true, true, TOL);
                let w0 = loop_wire(
                    one_loop(profile)?,
                    &SketchPlane {
                        o: frame.origin,
                        x: frame.x,
                        y: frame.y,
                    },
                )?;
                let w1 = loop_wire(
                    one_loop(top)?,
                    &SketchPlane {
                        o: along(frame.origin, frame.z, *height),
                        x: frame.x,
                        y: frame.y,
                    },
                )?;
                loft.add_wire(&w0);
                loft.add_wire(&w1);
                loft.build().map_err(fail)?;
                if !loft.is_done() {
                    return Err(Refusal::failed("loft failed"));
                }
                Ok(loft.shape().clone())
            }
            Primitive::Slab {
                frame,
                size,
                knots_u,
                knots_v,
                heights,
            } => Ok(MakeSlab::from_axes(
                axes(frame)?,
                size[0],
                size[1],
                knots_u.clone(),
                knots_v.clone(),
                heights.clone(),
            )
            .map_err(|e| Refusal::invalid(e.to_string()))?
            .solid()
            .map_err(fail)?
            .into_shape()),
        }
    }

    fn union(&mut self, a: &Shape, b: &Shape) -> Result<Shape, Refusal> {
        let mut op = Fuse::new(a.clone(), b.clone());
        op.build();
        if !op.is_done() {
            return Err(Refusal::failed("union failed"));
        }
        Ok(op.shape().clone())
    }

    fn intersection(&mut self, a: &Shape, b: &Shape) -> Result<Shape, Refusal> {
        let mut op = Common::new(a.clone(), b.clone());
        op.build();
        if !op.is_done() {
            return Err(Refusal::failed("intersection failed"));
        }
        Ok(op.shape().clone())
    }

    fn difference(&mut self, a: &Shape, b: &Shape) -> Result<Shape, Refusal> {
        let mut op = Cut::new(a.clone(), b.clone());
        op.build();
        if !op.is_done() {
            return Err(Refusal::failed("difference failed"));
        }
        Ok(op.shape().clone())
    }

    fn union_all(&mut self, solids: &[&Shape]) -> Result<Shape, Refusal> {
        if solids.is_empty() {
            return Err(Refusal::invalid("union_all of no solids"));
        }
        let mut op = Fuse::new_multi(
            vec![solids[0].clone()],
            solids[1..].iter().map(|s| (*s).clone()).collect(),
        );
        op.build();
        if !op.is_done() {
            return Err(Refusal::failed("union_all failed"));
        }
        Ok(op.shape().clone())
    }

    fn difference_all(&mut self, target: &Shape, tools: &[&Shape]) -> Result<Shape, Refusal> {
        let mut op = Cut::new_multi(
            vec![target.clone()],
            tools.iter().map(|s| (*s).clone()).collect(),
        );
        op.build();
        if !op.is_done() {
            return Err(Refusal::failed("difference_all failed"));
        }
        Ok(op.shape().clone())
    }

    fn volume(&mut self, s: &Shape) -> Result<f64, Refusal> {
        if !has_solid(s) {
            return Ok(0.0);
        }
        Ok(mass_props(s)?.mass())
    }

    fn area(&mut self, s: &Shape) -> Result<f64, Refusal> {
        if !has_solid(s) {
            return Ok(0.0);
        }
        let (props, _) = brep_gprop::surface_properties_full(s, 1e-9, false).map_err(fail)?;
        Ok(props.mass())
    }

    fn check(&mut self, s: &Shape) -> Result<Vec<String>, Refusal> {
        let an = Analyzer::new(s, false).map_err(fail)?;
        if an.is_valid_shape().map_err(fail)? {
            Ok(Vec::new())
        } else {
            Ok(vec!["BRepCheck_Analyzer: invalid".into()])
        }
    }

    fn centroid(&mut self, s: &Shape) -> Result<Option<Vec3>, Refusal> {
        if !has_solid(s) {
            return Ok(None);
        }
        Ok(Some(xyz(mass_props(s)?.centre_of_mass())))
    }

    fn inertia(&mut self, s: &Shape) -> Result<[[f64; 3]; 3], Refusal> {
        if !has_solid(s) {
            return Ok([[0.0; 3]; 3]);
        }
        let m = mass_props(s)?.matrix_of_inertia();
        Ok([
            [
                m.value(1, 1).map_err(fail)?,
                m.value(1, 2).map_err(fail)?,
                m.value(1, 3).map_err(fail)?,
            ],
            [
                m.value(2, 1).map_err(fail)?,
                m.value(2, 2).map_err(fail)?,
                m.value(2, 3).map_err(fail)?,
            ],
            [
                m.value(3, 1).map_err(fail)?,
                m.value(3, 2).map_err(fail)?,
                m.value(3, 3).map_err(fail)?,
            ],
        ])
    }

    fn classify(&mut self, s: &Shape, points: &[Vec3]) -> Result<Vec<Side>, Refusal> {
        if !has_solid(s) {
            return Ok(vec![Side::Out; points.len()]);
        }
        let mut c = SolidClassifier::new(s).map_err(fail)?;
        let mut out = Vec::with_capacity(points.len());
        for &p in points {
            c.perform(&pnt(p), TOL).map_err(fail)?;
            out.push(match c.state() {
                State::In => Side::In,
                State::On => Side::On,
                State::Out => Side::Out,
                State::Unknown => {
                    return Err(Refusal::failed(format!(
                        "the classifier could not place {p:?}"
                    )));
                }
            });
        }
        Ok(out)
    }

    fn closest(&mut self, s: &Shape, points: &[Vec3]) -> Result<Vec<Vec3>, Refusal> {
        let mut out = Vec::with_capacity(points.len());
        for &p in points {
            let v = MakeVertex::new(&pnt(p)).into_shape();
            let d =
                DistShapeShape::with_solid_tolerance(&v, s, TOL, ExtFlag::Min, ExtAlgo::Grad, 1)
                    .map_err(fail)?;
            if !d.is_done() || d.nb_solution() < 1 {
                return Err(Refusal::failed("closest failed"));
            }
            out.push(xyz(d.point_on_shape2(1).map_err(fail)?));
        }
        Ok(out)
    }

    fn distance(&mut self, a: &Shape, b: &Shape) -> Result<f64, Refusal> {
        let d = DistShapeShape::with_solid_tolerance(a, b, TOL, ExtFlag::Min, ExtAlgo::Grad, 1)
            .map_err(fail)?;
        if !d.is_done() {
            return Err(Refusal::failed("distance failed"));
        }
        d.value().map_err(fail)
    }

    fn betti(&mut self, s: &Shape) -> Result<[u64; 3], Refusal> {
        betti_numbers(s).map_err(fail)
    }

    fn section_area(&mut self, s: &Shape, origin: Vec3, normal: Vec3) -> Result<f64, Refusal> {
        section_area(s, pnt(origin), dir(normal)?).map_err(fail)
    }

    fn interference(&mut self, a: &Shape, b: &Shape) -> Result<Meeting, Refusal> {
        let m = solid_interference(a, b).map_err(fail)?;
        Ok(Meeting {
            volume: m.volume,
            gap: m.gap,
        })
    }

    fn normal(&mut self, s: &Shape, points: &[Vec3]) -> Result<Vec<Option<Vec3>>, Refusal> {
        let pts: Vec<Pnt> = points.iter().map(|&p| pnt(p)).collect();
        boundary_normals(s, &pts, PICK_TOL).map_err(fail)
    }

    fn curvature(&mut self, s: &Shape, points: &[Vec3]) -> Result<Vec<Option<[f64; 2]>>, Refusal> {
        let mut out = Vec::with_capacity(points.len());
        for &p in points {
            let v = MakeVertex::new(&pnt(p)).into_shape();
            let mut entries: Vec<(f64, Face)> = Vec::new();
            let mut ex = Explorer::find(s, ShapeEnum::Face);
            while ex.more() {
                let f = Face::from_shape_unchecked(ex.current().clone());
                ex.next();
                if let Ok(dist) =
                    DistShapeShape::new(f.as_shape(), &v, ExtFlag::Min, ExtAlgo::Grad, 1)
                    && let Ok(d) = dist.value()
                {
                    entries.push((d, f));
                }
            }
            let Some(nearest) = entries.iter().map(|(d, _)| *d).reduce(f64::min) else {
                out.push(None);
                continue;
            };
            let mut near: Vec<&Face> = Vec::new();
            for (d, f) in &entries {
                if *d <= nearest + PICK_TOL
                    && !near.iter().any(|o| o.as_shape().is_same(f.as_shape()))
                {
                    near.push(f);
                }
            }
            if near.len() != 1 {
                return Err(Refusal::unsupported(
                    "a point on an edge or a vertex, where several faces meet",
                ));
            }
            let face = near[0];
            let (Some(surf), loc) = bt::surface(face) else {
                out.push(None);
                continue;
            };
            let tr = loc.transformation();
            let pt_local = match tr.inverted() {
                Ok(inv) => pnt(p).transformed(&inv),
                Err(_) => pnt(p),
            };
            let mut sas = ShapeAnalysisSurface::new(surf.clone());
            let uv = sas.value_of_uv(pt_local, 1e-9);
            let Ok(props) = SLProps::new(&surf, uv.x(), uv.y(), 2, 1e-9) else {
                out.push(None);
                continue;
            };
            let (Some(kmin), Some(kmax)) = (props.min_curvature(), props.max_curvature()) else {
                out.push(None);
                continue;
            };
            let scale = tr.scale_factor().abs();
            let inv_scale = if scale > 1e-15 { 1.0 / scale } else { 1.0 };
            let flip = (face.orientation() == Orientation::Reversed) ^ tr.is_negative();
            let sign = if flip { -1.0 } else { 1.0 };
            let mut low = -sign * kmax * inv_scale;
            let mut high = -sign * kmin * inv_scale;
            if high < low {
                std::mem::swap(&mut low, &mut high);
            }
            out.push(Some([high, low]));
        }
        Ok(out)
    }

    fn raycast(&mut self, s: &Shape, origin: Vec3, direction: Vec3) -> Result<Vec<f64>, Refusal> {
        if !has_solid(s) {
            return Ok(Vec::new());
        }
        let mut hits = ShapeIntersector::new();
        hits.load(s, TOL).map_err(fail)?;
        hits.perform(&Lin::new(Ax1::new(pnt(origin), dir(direction)?)), 0.0, 1e9)
            .map_err(fail)?;
        Ok((1..=hits.nb_pnt()).map(|i| hits.w_parameter(i)).collect())
    }

    fn raycasts(&mut self, s: &Shape, rays: &[(Vec3, Vec3)]) -> Result<Vec<Vec<f64>>, Refusal> {
        if !has_solid(s) {
            return Ok(vec![Vec::new(); rays.len()]);
        }
        let mut hits = ShapeIntersector::new();
        hits.load(s, TOL).map_err(fail)?;
        let mut out = Vec::with_capacity(rays.len());
        for &(origin, direction) in rays {
            hits.perform(&Lin::new(Ax1::new(pnt(origin), dir(direction)?)), 0.0, 1e9)
                .map_err(fail)?;
            out.push((1..=hits.nb_pnt()).map(|i| hits.w_parameter(i)).collect());
        }
        Ok(out)
    }

    fn fillet(&mut self, s: &Shape, edges: &[Vec3], radius: f64) -> Result<Shape, Refusal> {
        let found = edges_at(s, edges)?;
        let mut algo = MakeFillet::new(s.clone());
        for e in &found {
            algo.add_radius(radius, e);
        }
        algo.build();
        if !algo.is_done() {
            return Err(Refusal::failed(format!(
                "fillet failed: {:?}",
                algo.last_error()
            )));
        }
        Ok(algo.shape().map_err(fail)?.clone())
    }

    fn fillet_radii(&mut self, s: &Shape, edges: &[Vec3], radii: &[f64]) -> Result<Shape, Refusal> {
        if edges.len() != radii.len() {
            return Err(Refusal::invalid("edges and radii length mismatch"));
        }
        let found = edges_at(s, edges)?;
        let mut algo = MakeFillet::new(s.clone());
        for (e, &r) in found.iter().zip(radii) {
            algo.add_radius(r, e);
        }
        algo.build();
        if !algo.is_done() {
            return Err(Refusal::failed(format!(
                "fillet_radii failed: {:?}",
                algo.last_error()
            )));
        }
        Ok(algo.shape().map_err(fail)?.clone())
    }

    fn fillet_variable(
        &mut self,
        s: &Shape,
        edge: Vec3,
        from: Vec3,
        r_from: f64,
        r_to: f64,
    ) -> Result<Shape, Refusal> {
        let e = edges_at(s, &[edge])?.pop().unwrap();
        let v0 = top_exp::first_vertex(&e, false);
        let v1 = top_exp::last_vertex(&e, false);
        let p_from = pnt(from);
        let (r1, r2) = if bt::pnt(&v0).distance(&p_from) > bt::pnt(&v1).distance(&p_from) {
            (r_to, r_from)
        } else {
            (r_from, r_to)
        };
        let mut algo = MakeFillet::new(s.clone());
        algo.add_variable_linear(r1, r2, &e);
        algo.build();
        if !algo.is_done() {
            return Err(Refusal::failed(format!(
                "fillet_variable failed: {:?}",
                algo.last_error()
            )));
        }
        Ok(algo.shape().map_err(fail)?.clone())
    }

    fn fillet_conic(
        &mut self,
        s: &Shape,
        edges: &[Vec3],
        setback: f64,
        rho: f64,
    ) -> Result<Shape, Refusal> {
        let found = edges_at(s, edges)?;
        let mut algo = MakeFillet::new(s.clone());
        for e in &found {
            algo.add_section(BlendSection::Conic { rho }, setback, setback, e, None)
                .map_err(fail)?;
        }
        algo.build();
        if !algo.is_done() {
            return Err(Refusal::failed(format!(
                "fillet_conic failed: {:?}",
                algo.last_error()
            )));
        }
        Ok(algo.shape().map_err(fail)?.clone())
    }

    fn fillet_g2(
        &mut self,
        s: &Shape,
        edges: &[Vec3],
        offset: f64,
        center: f64,
    ) -> Result<Shape, Refusal> {
        let found = edges_at(s, edges)?;
        fillet_g2(s, &found, offset, center).map_err(fail)
    }

    fn fillet_setback(
        &mut self,
        s: &Shape,
        edges: &[Vec3],
        radius: f64,
        setback: f64,
    ) -> Result<Shape, Refusal> {
        let found = edges_at(s, edges)?;
        fillet_setback(s, &found, radius, setback).map_err(fail)
    }

    fn fillet_setback_g2(
        &mut self,
        s: &Shape,
        edges: &[Vec3],
        radius: f64,
        setback: f64,
    ) -> Result<Shape, Refusal> {
        let found = edges_at(s, edges)?;
        fillet_setback_g2(s, &found, radius, setback).map_err(fail)
    }

    fn fillet_faces(
        &mut self,
        s: &Shape,
        face_a: Vec3,
        face_b: Vec3,
        radius: f64,
    ) -> Result<Shape, Refusal> {
        let found = faces_at(s, &[face_a, face_b])?;
        fillet_faces(s, &found[0], &found[1], radius).map_err(fail)
    }

    fn full_round(
        &mut self,
        s: &Shape,
        side_a: Vec3,
        middle: Vec3,
        side_b: Vec3,
    ) -> Result<Shape, Refusal> {
        let found = faces_at(s, &[side_a, middle, side_b])?;
        full_round(s, &found[0], &found[1], &found[2]).map_err(fail)
    }

    fn chamfer(&mut self, s: &Shape, edges: &[Vec3], distance: f64) -> Result<Shape, Refusal> {
        let found = edges_at(s, edges)?;
        let mut algo = MakeChamfer::new(s.clone());
        for e in &found {
            algo.add_sym(distance, e);
        }
        algo.build();
        if !algo.is_done() {
            return Err(Refusal::failed("chamfer failed"));
        }
        Ok(algo.shape().map_err(fail)?.clone())
    }

    fn chamfer_distances(
        &mut self,
        s: &Shape,
        edges: &[Vec3],
        distances: &[f64],
    ) -> Result<Shape, Refusal> {
        if edges.len() != distances.len() {
            return Err(Refusal::invalid("edges and distances length mismatch"));
        }
        let found = edges_at(s, edges)?;
        let mut algo = MakeChamfer::new(s.clone());
        for (e, &d) in found.iter().zip(distances) {
            algo.add_sym(d, e);
        }
        algo.build();
        if !algo.is_done() {
            return Err(Refusal::failed("chamfer_distances failed"));
        }
        Ok(algo.shape().map_err(fail)?.clone())
    }

    fn chamfer_two(
        &mut self,
        s: &Shape,
        edge: Vec3,
        face: Vec3,
        d1: f64,
        d2: f64,
    ) -> Result<Shape, Refusal> {
        let e = edges_at(s, &[edge])?.pop().unwrap();
        let f = faces_at(s, &[face])?.pop().unwrap();
        let mut algo = MakeChamfer::new(s.clone());
        algo.add_two_dist(d1, d2, &e, &f);
        algo.build();
        if !algo.is_done() {
            return Err(Refusal::failed("chamfer_two failed"));
        }
        Ok(algo.shape().map_err(fail)?.clone())
    }

    fn loft_through(
        &mut self,
        frame: &Frame,
        profiles: &[Profile],
        heights: &[f64],
    ) -> Result<Shape, Refusal> {
        if profiles.len() != heights.len() {
            return Err(Refusal::invalid("profiles and heights length mismatch"));
        }
        let mut algo = ThruSections::new(true, false, TOL);
        for (prof, &h) in profiles.iter().zip(heights) {
            let plane = SketchPlane {
                o: along(frame.origin, frame.z, h),
                x: frame.x,
                y: frame.y,
            };
            if prof.loops.len() == 1 {
                algo.add_wire(&loop_wire(&prof.loops[0], &plane)?);
            } else {
                let wires: Result<Vec<Wire>, Refusal> =
                    prof.loops.iter().map(|lp| loop_wire(lp, &plane)).collect();
                algo.add_section_wires(&wires?);
            }
        }
        algo.build().map_err(fail)?;
        if !algo.is_done() {
            return Err(Refusal::failed("loft_through failed"));
        }
        Ok(algo.shape().clone())
    }

    fn offset(&mut self, s: &Shape, distance: f64) -> Result<Shape, Refusal> {
        let mut algo = MakeOffsetShape::new();
        algo.perform_by_join(
            s,
            distance,
            TOL,
            OffsetMode::Skin,
            false,
            false,
            JoinType::Arc,
            false,
        );
        if !algo.is_done() {
            return Err(Refusal::failed("offset failed"));
        }
        Ok(algo.shape().clone())
    }

    fn offset_faces(&mut self, s: &Shape, faces: &[Vec3], distance: f64) -> Result<Shape, Refusal> {
        let found = faces_at(s, faces)?;
        let mut algo = MakeOffset::new();
        algo.initialize(
            s,
            0.0,
            TOL,
            OffsetMode::Skin,
            false,
            false,
            JoinType::Intersection,
            false,
            false,
        );
        for f in &found {
            algo.set_offset_on_face(f, distance);
        }
        algo.make_offset_shape();
        if !algo.is_done() {
            return Err(Refusal::failed(format!(
                "offset_faces failed: {:?}",
                algo.error()
            )));
        }
        Ok(algo.shape().clone())
    }

    fn delete_faces(&mut self, s: &Shape, faces: &[Vec3]) -> Result<Shape, Refusal> {
        let found = faces_at(s, faces)?;
        let mut algo = Defeaturing::new();
        algo.set_shape(s.clone());
        algo.add_faces_to_remove(found);
        algo.set_run_parallel(false);
        algo.build();
        if !algo.is_done() {
            return Err(Refusal::failed("delete_faces failed"));
        }
        Ok(algo.shape().clone())
    }

    fn move_faces(
        &mut self,
        s: &Shape,
        faces: &[Vec3],
        matrix: [[f64; 4]; 3],
    ) -> Result<Shape, Refusal> {
        let found = faces_at(s, faces)?;
        let mut algo = MoveFaces::new(s, &found, matrix, TOL);
        algo.build();
        if !algo.is_done() {
            return Err(if algo.is_invalid_input() {
                Refusal::invalid(algo.error_message().to_string())
            } else {
                Refusal::failed(format!("move_faces failed: {}", algo.error_message()))
            });
        }
        Ok(algo.shape().clone())
    }

    fn thicken(&mut self, s: &Shape, faces: &[Vec3], thickness: f64) -> Result<Shape, Refusal> {
        let found = faces_at(s, faces)?;
        let mut algo = MakeThickSolid::new();
        algo.make_thick_solid_faces(&found, thickness, TOL, JoinType::Intersection);
        if !algo.is_done() {
            return Err(Refusal::failed(format!(
                "thicken failed: {:?}",
                algo.make_offset().error()
            )));
        }
        Ok(algo.shape().clone())
    }

    fn shell(&mut self, s: &Shape, open: &[Vec3], thickness: f64) -> Result<Shape, Refusal> {
        let mut algo = MakeThickSolid::new();
        if open.is_empty() {
            algo.make_closed_hollow_by_join(s, -thickness, TOL, false, false, JoinType::Arc);
        } else {
            let removed = faces_at(s, open)?;
            algo.make_thick_solid_by_join(
                s,
                &removed,
                -thickness,
                TOL,
                OffsetMode::Skin,
                false,
                false,
                JoinType::Arc,
                false,
            );
        }
        if !algo.is_done() {
            return Err(Refusal::failed("shell failed"));
        }
        Ok(algo.shape().clone())
    }

    fn draft(
        &mut self,
        s: &Shape,
        faces: &[Vec3],
        origin: Vec3,
        pull: Vec3,
        angle: f64,
    ) -> Result<Shape, Refusal> {
        let found = faces_at(s, faces)?;
        let pull_dir = dir(pull)?;
        let neutral = Pln::from_pnt_dir(pnt(origin), pull_dir);
        let mut algo = DraftAngle::new(s);
        for f in &found {
            algo.add(f, pull_dir, angle, neutral, false);
            if !algo.add_done() {
                return Err(Refusal::failed(format!(
                    "a face could not be drafted: {:?}",
                    algo.status()
                )));
            }
        }
        algo.build();
        if !algo.is_done() {
            return Err(Refusal::failed(format!(
                "draft failed: {:?}",
                algo.status()
            )));
        }
        algo.shape().map_err(fail)
    }

    fn write_step(&mut self, s: &Shape) -> Result<String, Refusal> {
        write_step(s, "shape").map_err(fail)
    }

    fn read_step(&mut self, text: &str) -> Result<Shape, Refusal> {
        let imp = read_step(text.as_bytes()).map_err(fail)?;
        Ok(imp.shape)
    }

    fn sew(&mut self, text: &str, tolerance: f64) -> Result<Shape, Refusal> {
        let shape = read_step(text.as_bytes()).map_err(fail)?.shape;
        let mut sewing = Sewing::new(tolerance, true, true, true, false);
        let mut ex = Explorer::find(&shape, ShapeEnum::Face);
        while ex.more() {
            sewing.add(ex.current()).map_err(fail)?;
            ex.next();
        }
        sewing.perform().map_err(fail)?;
        let sewn = sewing.sewed_shape();
        let mut shells = Vec::new();
        let mut sex = Explorer::find(sewn, ShapeEnum::Shell);
        while sex.more() {
            shells.push(Shell::from_shape_unchecked(sex.current().clone()));
            sex.next();
        }
        if shells.len() != 1 {
            return Err(Refusal::failed(format!(
                "sewing gave {} shells",
                shells.len()
            )));
        }
        let mut solid = MakeSolid::from_shells(&shells)
            .map_err(fail)?
            .solid()
            .clone();
        orient_closed_solid(&mut solid).map_err(fail)?;
        Ok(solid.into_shape())
    }

    fn transform(&mut self, s: &Shape, m: [[f64; 4]; 3]) -> Result<Shape, Refusal> {
        let mut t = Trsf::new();
        t.set_values(
            m[0][0], m[0][1], m[0][2], m[0][3], m[1][0], m[1][1], m[1][2], m[1][3], m[2][0],
            m[2][1], m[2][2], m[2][3],
        )
        .map_err(|e| Refusal::invalid(format!("invalid similarity transform: {e}")))?;
        let algo = Transform::new(s, &t, true).map_err(fail)?;
        if !algo.is_done() {
            return Err(Refusal::failed("transform failed"));
        }
        Ok(algo.shape().map_err(fail)?.clone())
    }

    fn affine(&mut self, s: &Shape, m: [[f64; 4]; 3]) -> Result<Shape, Refusal> {
        let mat = Mat::new(
            m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2],
        );
        let mut g = GTrsf::new();
        g.set_vectorial_part(&mat);
        g.set_translation_part(&XYZ::new(m[0][3], m[1][3], m[2][3]));
        gtransform(s, &g).map_err(fail)
    }

    fn bounding_box(&mut self, s: &Shape) -> Result<[Vec3; 2], Refusal> {
        let mut b = BndBox::new();
        brep_bnd_lib::add_optimal(s, &mut b, false, false).map_err(fail)?;
        let (xmin, ymin, zmin, xmax, ymax, zmax) = b.get().map_err(fail)?;
        Ok([[xmin, ymin, zmin], [xmax, ymax, zmax]])
    }

    fn split(&mut self, s: &Shape, origin: Vec3, normal: Vec3) -> Result<(Shape, Shape), Refusal> {
        let n = dir(normal)?;
        let plane = Arc::new(Surface::Plane(Plane::from_pnt_dir(pnt(origin), n)));
        let plane_face = MakeFace::surface(&plane, TOL)
            .map_err(fail)?
            .face_result()
            .map_err(fail)?
            .clone();
        let mut splitter = SplitterApi::new();
        splitter.set_arguments(vec![s.clone()]);
        splitter.set_tools(vec![plane_face.into_shape()]);
        splitter.build();
        if !splitter.is_done() {
            return Err(Refusal::failed("split failed"));
        }
        let b = Builder;
        let above = b.make_compound();
        let below = b.make_compound();
        let mut ex = Explorer::find(splitter.shape(), ShapeEnum::Solid);
        while ex.more() {
            let solid = ex.current().clone();
            ex.next();
            let cm = mass_props(&solid)?.centre_of_mass();
            let side = dot(sub(xyz(cm), origin), normal);
            if side > 0.0 {
                b.add(above.as_shape(), &solid).map_err(fail)?;
            } else {
                b.add(below.as_shape(), &solid).map_err(fail)?;
            }
        }
        Ok((above.into_shape(), below.into_shape()))
    }

    fn section(
        &mut self,
        s: &Shape,
        origin: Vec3,
        normal: Vec3,
        tolerance: f64,
    ) -> Result<Vec<Vec<Vec3>>, Refusal> {
        let n = dir(normal)?;
        let plane = Arc::new(Surface::Plane(Plane::from_pnt_dir(pnt(origin), n)));
        let plane_face = MakeFace::surface(&plane, TOL)
            .map_err(fail)?
            .face_result()
            .map_err(fail)?
            .clone();
        let mut sec = SectionApi::new(s.clone(), plane_face.into_shape(), false);
        sec.set_approximation(true);
        sec.build();
        if !sec.is_done() {
            return Err(Refusal::failed("section failed"));
        }
        let mut pieces = Vec::new();
        let mut ex = Explorer::find(sec.shape(), ShapeEnum::Edge);
        while ex.more() {
            let edge = Edge::from_shape_unchecked(ex.current().clone());
            ex.next();
            let Ok((Some(c), u0, u1)) = bt::curve_transformed(&edge) else {
                continue;
            };
            let adaptor =
                occt_geom::adaptor::GeomAdaptorCurve::with_bounds(&c, u0, u1).map_err(fail)?;
            let sampler =
                QuasiUniformDeflection::new(&adaptor, tolerance, u0, u1, occt_geom::Shape::C1)
                    .map_err(fail)?;
            let nb = sampler.nb_points().map_err(fail)?;
            let mut pts = Vec::with_capacity(nb as usize);
            for k in 1..=nb {
                let u = sampler.parameter(k).map_err(fail)?;
                pts.push(xyz(c.value(u).map_err(fail)?));
            }
            if pts.len() >= 2 {
                pieces.push(pts);
            }
        }
        Ok(pieces)
    }

    fn project(
        &mut self,
        s: &Shape,
        direction: Vec3,
        tolerance: f64,
    ) -> Result<Projection, Refusal> {
        let d = dir(direction)?;
        let (u_vec, _) = brep_protocol::view_axes(dir_xyz(d));
        let view = Ax2::new(Pnt::new(0.0, 0.0, 0.0), d.reversed(), dir(u_vec)?).map_err(fail)?;
        let mut algo = HlrAlgo::new();
        algo.add(s.clone(), 0);
        algo.set_projector(Projector::from_ax2(&view));
        algo.update().map_err(fail)?;
        algo.hide();
        let to_shape = HlrToShape::new(&algo);
        let res = to_shape.all_results();
        let visible = res
            .v_sharp
            .iter()
            .chain(res.v_outline.iter())
            .map(|e| sample_hlr_edge(e, tolerance))
            .filter(|pts| pts.len() >= 2)
            .collect();
        let hidden = res
            .h_sharp
            .iter()
            .chain(res.h_outline.iter())
            .map(|e| sample_hlr_edge(e, tolerance))
            .filter(|pts| pts.len() >= 2)
            .collect();
        Ok(Projection::new(visible, hidden))
    }

    fn mesh(&mut self, s: &Shape, tolerance: f64) -> Result<Mesh, Refusal> {
        let mesher = IncrementalMesh::new(s, tolerance, false, 0.5);
        if !mesher.is_done() {
            return Err(Refusal::failed("meshing failed"));
        }
        let mr = mesher.result();
        let mut positions = Vec::new();
        let mut triangles = Vec::new();
        let mut ex = Explorer::find(s, ShapeEnum::Face);
        while ex.more() {
            let face = Face::from_shape_unchecked(ex.current().clone());
            ex.next();
            let Some((fi, rel)) = mr.occurrence_of(&face) else {
                return Err(Refusal::failed("a face has no triangulation"));
            };
            let Some(tri) = mr.faces[fi].1.as_ref() else {
                return Err(Refusal::failed("a face has no triangulation"));
            };
            let first = positions.len() as u32;
            for node in &tri.nodes {
                let p = match &rel {
                    Some(t) => node.transformed(t),
                    None => *node,
                };
                positions.push(xyz(p));
            }
            let flip = (face.orientation() == Orientation::Reversed)
                ^ rel.as_ref().is_some_and(|t| t.is_negative());
            for &[a, b, c] in &tri.triangles {
                let (t0, t1, t2) = (
                    first + a as u32 - 1,
                    first + b as u32 - 1,
                    first + c as u32 - 1,
                );
                triangles.push(if flip { [t0, t2, t1] } else { [t0, t1, t2] });
            }
        }
        Ok(Mesh::new(positions, triangles))
    }

    fn display(&mut self, s: &Shape, tolerance: f64) -> Result<Display, Refusal> {
        let mesher = IncrementalMesh::new(s, tolerance, false, 0.5);
        if !mesher.is_done() {
            return Err(Refusal::failed("meshing failed"));
        }
        let mr = mesher.result();
        let mut out_faces = Vec::new();
        let mut drawn: Vec<Face> = Vec::new();
        let mut ex = Explorer::find(s, ShapeEnum::Face);
        while ex.more() {
            let face = Face::from_shape_unchecked(ex.current().clone());
            ex.next();
            let Some((fi, rel)) = mr.occurrence_of(&face) else {
                continue;
            };
            let Some(tri) = mr.faces[fi].1.as_ref() else {
                continue;
            };
            let mut positions = Vec::with_capacity(tri.nodes.len());
            let mut normals = Vec::with_capacity(tri.nodes.len());
            for (idx, node) in tri.nodes.iter().enumerate() {
                let p = match &rel {
                    Some(t) => node.transformed(t),
                    None => *node,
                };
                positions.push(xyz(p));
                let n = tri
                    .uv_nodes
                    .get(idx)
                    .and_then(|&uv| face_outward_normal(&face, uv))
                    .unwrap_or([0.0, 0.0, 1.0]);
                normals.push(n);
            }
            let flip = (face.orientation() == Orientation::Reversed)
                ^ rel.as_ref().is_some_and(|t| t.is_negative());
            let mut triangles = Vec::with_capacity(tri.triangles.len());
            for &[a, b, c] in &tri.triangles {
                let (t0, t1, t2) = ((a - 1) as u32, (b - 1) as u32, (c - 1) as u32);
                triangles.push(if flip { [t0, t2, t1] } else { [t0, t1, t2] });
            }
            split_apexes(
                &face,
                tri,
                rel.as_ref(),
                &mut positions,
                &mut normals,
                &mut triangles,
            );
            out_faces.push(DisplayFace::new(positions, normals, triangles));
            drawn.push(face);
        }

        // Collect each edge once with the faces it bounds.
        let mut bounded: Vec<(Edge, Vec<Face>)> = Vec::new();
        for face in &drawn {
            let mut eex = Explorer::find(face.as_shape(), ShapeEnum::Edge);
            while eex.more() {
                let edge = Edge::from_shape_unchecked(eex.current().clone());
                eex.next();
                if let Some((_, flist)) = bounded
                    .iter_mut()
                    .find(|(e, _)| e.as_shape().is_same(edge.as_shape()))
                {
                    if !flist.iter().any(|f| f.as_shape().is_same(face.as_shape())) {
                        flist.push(face.clone());
                    }
                } else {
                    bounded.push((edge, vec![face.clone()]));
                }
            }
        }

        let mut out_edges = Vec::new();
        let mut out_seams = Vec::new();
        for (edge, faces) in bounded {
            if bt::degenerated(&edge) {
                continue;
            }
            let seam = bt::is_closed_on_face(&edge, &faces[0]);
            let Some((fi, rel)) = mr.occurrence_of(&faces[0]) else {
                continue;
            };
            let Some(tri) = mr.faces[fi].1.as_ref() else {
                continue;
            };
            let poly = mr.edge_polys_by_face.get(fi).and_then(|list| {
                list.iter()
                    .find(|(e, _)| e.as_shape().is_same(edge.as_shape()))
                    .and_then(|(_, ps)| ps.first())
            });
            let Some(poly) = poly else {
                continue;
            };
            let points: Vec<Vec3> = poly
                .nodes
                .iter()
                .filter_map(|&nid| {
                    let node = tri.nodes.get(nid.saturating_sub(1))?;
                    let p = match &rel {
                        Some(t) => node.transformed(t),
                        None => *node,
                    };
                    Some(xyz(p))
                })
                .collect();
            if points.len() < 2 {
                continue;
            }
            if seam {
                out_seams.push(points);
                continue;
            }
            let face_ids: Vec<u32> = faces
                .iter()
                .filter_map(|f| {
                    drawn
                        .iter()
                        .position(|df| df.as_shape().is_same(f.as_shape()))
                        .map(|i| i as u32)
                })
                .collect();
            let (turn, split) = if faces.len() == 2 {
                let t = if !poly.parameters.is_empty() {
                    edge_turn(&edge, &faces[0], &faces[1], &poly.parameters)
                } else {
                    None
                };
                (t, same_surface(&faces[0], &faces[1]))
            } else {
                (None, false)
            };
            out_edges.push(DisplayEdge::new(points, face_ids, turn, split));
        }
        Ok(Display::new(out_faces, out_edges, out_seams))
    }
}

fn main() -> io::Result<()> {
    serve(&mut OcctRs)
}
