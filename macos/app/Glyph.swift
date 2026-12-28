import SwiftUI

struct Glyph: View {
    var body: some View {
        Canvas { ctx,size in
            let u = size.width / 100
            let points = [(23.0,51.0),(49,26),(76,26),(49,76),(76,76),(76,51)]
                .map { CGPoint(x:$0.0*u, y:$0.1*u) }
            for (i,j,color) in [(0,1,Color.sea),(1,2,.sea),(0,3,.iris),(3,4,.iris),(0,5,.sea)] {
                var path=Path()
                path.move(to:points[i])
                path.addLine(to:points[j])
                ctx.stroke(path,with:.color(color.opacity(0.85)),style:StrokeStyle(lineWidth:4.5*u,lineCap:.round))
            }
            for i in points.indices {
                let r=(i==0 ? 8 : 6.5)*u, p=points[i]
                let ring=Path(ellipseIn:CGRect(x:p.x-r,y:p.y-r,width:2*r,height:2*r))
                ctx.fill(ring,with:.color(i==3 || i==4 ? .iris : .sea))
            }
        }.aspectRatio(1,contentMode:.fit)
    }
}
